"""
카메라 전용 단어 판정 전/후 비교 (AI Hub 정면 영상을 MediaPipe 로 다시 뽑은 클립, 실제 서버 엔진으로 구간 자르기)
=============================================================================================================
1) cache: 클립마다 서버 엔진(HybridRecognitionEngine)을 그대로 돌려 첫 분류 순간의 기존 모델 확률과 카메라 창을 저장
2) report: 수업 덱(curriculum.WORD_DECKS)마다 목표 단어 판정 정확도
     - 기존: session._target_accept 규칙 (수업 단어 중 1등 + 2등보다 1.5배)
     - 새 모델: camera_words (수업 단어 중 1등, deck_margin)
   새 모델은 수어자를 나눠 학습한 모델로만 그 수어자를 잰다 (--fold_models DIR1,DIR2,... 각 폴더 camera_words.json 의 test_signers)

usage (server/ 에서):
  python ../ml/tools/eval_camera_words.py cache  --raw C:/handtalk/mp_raw/words --csv C:/handtalk/mp_raw/clips.csv --out C:/handtalk/mp_raw/engine_cache.npz
  python ../ml/tools/eval_camera_words.py report --cache C:/handtalk/mp_raw/engine_cache.npz --fold_models A,B,C
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_eval import load_frames, run_word_engine, sensor_frame  # noqa: E402,F401


def cmd_cache(a):
    import camera_eval as ce
    from app.services.tutor.curriculum import WORD_DECKS
    deck_words = {w for d in WORD_DECKS for w in d["words"]}
    rows = [r for r in csv.DictReader(open(a.csv, encoding="utf-8-sig")) if r["word"] in deck_words]
    names, probs, wins, tss, firsts = [], [], [], [], []
    for k, r in enumerate(rows):
        p = os.path.join(a.raw, r["name"] + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        W, H = (int(v) for v in d["size"])
        frames = load_frames(p)
        # 엔진은 화면 비율을 SensorFrame.aspect 로 받는다
        orig = ce.sensor_frame
        ce.sensor_frame = lambda fr, i, t0=1000.0, aspect=W / H: orig(fr, i, t0, aspect)
        try:
            outs = run_word_engine(frames)
        finally:
            ce.sensor_frame = orig
        if not outs:
            names.append(r["name"]); probs.append(None); wins.append(None); tss.append(None); firsts.append("")
            continue
        o = outs[0]
        names.append(r["name"]); probs.append(o["probs"].astype(np.float16))
        wins.append(o["cam_window"]); tss.append(o["cam_ts"]); firsts.append(o["label"])
        if k % 200 == 0:
            print(k, len(rows), r["name"], o["label"], flush=True)
    keep = [i for i, p in enumerate(probs) if p is not None]
    lens = np.array([len(wins[i]) for i in keep])
    np.savez_compressed(a.out, names=np.array([names[i] for i in keep]), probs=np.stack([probs[i] for i in keep]),
                        win=np.concatenate([wins[i] for i in keep]), ts=np.concatenate([tss[i] for i in keep]),
                        lens=lens, first=np.array([firsts[i] for i in keep]),
                        missing=np.array([names[i] for i, p in enumerate(probs) if p is None]))
    print("saved", a.out, len(keep), "classified,", len(names) - len(keep), "no classification")


def cmd_report(a):
    from app.services.tutor.curriculum import WORD_DECKS
    from app.services.recognition.engine import VOCAB_INDEX
    from app.services.recognition.camera_words import CameraWordRecognizer
    rows = {r["name"]: r for r in csv.DictReader(open(a.csv, encoding="utf-8-sig"))}
    c = np.load(a.cache)
    names, probs, lens = list(c["names"]), c["probs"].astype(np.float32), c["lens"]
    off = np.concatenate([[0], np.cumsum(lens)])
    win = [c["win"][off[i]:off[i + 1]] for i in range(len(names))]
    ts = [c["ts"][off[i]:off[i + 1]] for i in range(len(names))]
    missing = set(c["missing"])
    folds = []
    for d in (a.fold_models.split(",") if a.fold_models else []):
        m = CameraWordRecognizer(d)
        meta = json.load(open(os.path.join(d, "camera_words.json"), encoding="utf-8"))
        folds.append((set(meta["test_signers"]), m))
    margin_old = a.margin
    res = {}
    for deck in WORD_DECKS:
        words = deck["words"]
        for w in words:
            for n in [n for n, r in rows.items() if r["word"] == w]:
                signer = rows[n]["signer"]
                if a.signers and signer not in a.signers.split(","):
                    continue
                key = deck["id"]
                st = res.setdefault(key, {"n": 0, "old_pass": 0, "old_top1": 0, "new_pass": 0, "new_top1": 0, "new_n": 0,
                                          "old_fa": 0, "new_fa": 0, "fa_n": 0, "new_fa_n": 0})
                st["n"] += 1
                in_fold = any(signer in t for t, _ in folds)
                st["new_n"] += in_fold          # 엔진이 분류하지 않은 클립도 분모에 (실패로)
                if n in missing or n not in names:
                    continue      # 엔진이 분류하지 않음 = 둘 다 실패
                i = names.index(n)
                p = probs[i]
                ranked = sorted([x for x in words if x in VOCAB_INDEX], key=lambda x: p[VOCAB_INDEX[x]], reverse=True)
                r1 = p[VOCAB_INDEX[ranked[0]]] / max(p[VOCAB_INDEX[ranked[1]]], 1e-12)
                st["old_top1"] += ranked[0] == w
                st["old_pass"] += ranked[0] == w and r1 >= margin_old
                # 잘못 통과: 이 동작을 다른 수업 단어의 차례에 했을 때 통과되는 비율
                others = [x for x in words if x != w]
                st["fa_n"] += len(others)
                st["old_fa"] += sum(ranked[0] == o and r1 >= margin_old for o in others)
                for test_s, m in folds:
                    if signer in test_s:
                        rk = m.rank(win[i], ts[i], words)
                        if rk:
                            top = list(rk)
                            ratio = rk[top[0]] / max(rk[top[1]], 1e-12)
                            st["new_top1"] += top[0] == w
                            st["new_pass"] += top[0] == w and ratio >= m.margin
                            st["new_fa"] += sum(top[0] == o and ratio >= m.margin for o in others)
                        st["new_fa_n"] += len(others)
    tot = {k: sum(v[k] for v in res.values()) for k in ("n", "old_pass", "old_top1", "new_pass", "new_top1", "new_n",
                                                       "old_fa", "new_fa", "fa_n", "new_fa_n")}
    for k, v in list(res.items()) + [("전체", tot)]:
        nn = max(v["new_n"], 1)
        print(f"{k:10s} n={v['n']:4d}  기존 판정 {v['old_pass'] / v['n']:.1%} (덱 1등 {v['old_top1'] / v['n']:.1%})"
              f"  |  새 모델 판정 {v['new_pass'] / nn:.1%} (덱 1등 {v['new_top1'] / nn:.1%}, n={v['new_n']})"
              f"  |  다른 단어 잘못 통과 기존 {v['old_fa'] / max(v['fa_n'], 1):.1%} 새 {v['new_fa'] / max(v['new_fa_n'], 1):.1%}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache"); c.add_argument("--raw", required=True); c.add_argument("--csv", required=True)
    c.add_argument("--out", required=True)
    r = sub.add_parser("report"); r.add_argument("--cache", required=True); r.add_argument("--csv", required=True)
    r.add_argument("--fold_models", default=""); r.add_argument("--signers", default="")
    r.add_argument("--margin", type=float, default=1.5)
    a = ap.parse_args()
    {"cache": cmd_cache, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
