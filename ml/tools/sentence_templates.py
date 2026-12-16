"""
상황 문장 판정용 예시 동작(템플릿) — AI Hub 정면 문장 영상을 MediaPipe 로 다시 뽑은 클립
========================================================================================
상황 문장 모드는 지금 해야 할 문장(대화 차례)을 안다. 사용자의 한 문장 동작을 이 상황의 문장들 각각의
여러 수어자 예시와 비교해(가까운 예시 찾기), 지금 문장과 가장 가까우면 맞힌 것으로 본다.
CTC 문장 모델이 웹캠 좌표에서 글로스를 하나씩 틀리는 경우를 보완한다.

usage (server/ 에서):
  python ../ml/tools/sentence_templates.py build --raw C:/handtalk/mp_raw/sentences --csv C:/handtalk/mp_raw/sentences.csv --out ml/models/sentence_templates.npz
  python ../ml/tools/sentence_templates.py eval  --data ml/models/sentence_templates.npz
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "server"))


def cmd_build(a):
    import camera_eval as ce
    from app.services.recognition.sentence_match import segment_active
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    X, lens, gl, sg = [], [], [], []
    for r in rows:
        p = os.path.join(a.raw, "sent_" + r["name"] + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        W, H = (int(v) for v in d["size"])
        x = ce.fused_sequence(ce.load_frames(p), aspect=W / H, loc=True)
        x = segment_active(x)
        if x is None:
            continue
        X.append(x); lens.append(len(x)); gl.append(r["glosses"]); sg.append(r["signer"])
    np.savez_compressed(a.out, X=np.concatenate(X), lens=np.array(lens), glosses=np.array(gl), signers=np.array(sg))
    print("saved", a.out, len(X))


def cmd_eval(a):
    from app.services.recognition.sentence_match import SentenceMatcher
    from app.services.tutor.curriculum import SCENARIOS
    m = SentenceMatcher(a.data)
    st = defaultdict(lambda: [0, 0])
    for i in range(len(m.glosses)):
        tgt = m.glosses[i].split()
        sc = next((s for s in SCENARIOS if tgt in [t["gloss"] for t in s["turns"]]), None)
        if sc is None:
            continue
        cands = [" ".join(t["gloss"]) for t in sc["turns"]]
        best, share = m.match(m.seqs[i], cands, exclude_signer=m.signers[i])
        ok = best == m.glosses[i] and share >= m.min_share
        st[m.glosses[i]][0] += ok; st[m.glosses[i]][1] += 1
        st["전체"][0] += ok; st["전체"][1] += 1
    for k, (h, n) in st.items():
        print(f"{k:24s} {h}/{n} = {h / n:.1%}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--raw", required=True); b.add_argument("--csv", required=True)
    b.add_argument("--out", required=True)
    e = sub.add_parser("eval"); e.add_argument("--data", required=True)
    a = ap.parse_args()
    {"build": cmd_build, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
