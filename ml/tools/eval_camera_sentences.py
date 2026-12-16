"""
상황 문장 인식 (카메라 전용) 전/후 평가 — AI Hub 정면 문장 영상을 MediaPipe 로 다시 뽑은 클립을 실제 서버 코드에 흘려 넣는다.
  기존: 문장 인식기(CTC)를 그 상황 글로스로 좁혀서, 목표 글로스 순서가 결과 안에 있으면 정답 (session.py 와 같은 규칙)
  새: 기존 OR 예시 비교(sentence_match.py, 같은 수어자 예시는 빼고 = 처음 보는 사람) 가 목표 문장
  잘못 통과: 문장이 아닌 단어 클립(엉뚱한 동작)을 넣었을 때 상황 문장 중 하나로 통과되는 비율
usage (server/ 에서): python ../ml/tools/eval_camera_sentences.py --raw C:/handtalk/mp_raw/sentences --csv C:/handtalk/mp_raw/sentences.csv
                       [--words C:/handtalk/mp_raw/words --set_threshold ml/models/sentence_templates.npz]
"""
import argparse, csv, os, random, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_eval as ce

ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--csv", required=True)
ap.add_argument("--templates", default="ml/models/sentence_templates.npz")
ap.add_argument("--words", default=""); ap.add_argument("--set_threshold", default="")
a = ap.parse_args()
from app.services.tutor.curriculum import SCENARIOS
from app.services.recognition.sentence_match import SentenceMatcher, segment_active
m = SentenceMatcher(a.templates)
rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
recs = []
for r in rows:
    tgt = r["glosses"].split()
    sc = next((s for s in SCENARIOS if tgt in [t["gloss"] for t in s["turns"]]), None)
    p = os.path.join(a.raw, "sent_" + r["name"] + ".npz")
    if sc is None or not os.path.exists(p):
        continue
    allowed = {g for t in sc["turns"] for g in t["gloss"]}
    cands = [" ".join(t["gloss"]) for t in sc["turns"]]
    d = np.load(p); W, H = (int(v) for v in d["size"])
    fr = ce.load_frames(p)
    orig = ce.sensor_frame
    ce.sensor_frame = lambda f, i, t0=1000.0, aspect=W / H: orig(f, i, t0, aspect)
    outs = ce.run_sentence(fr, allowed=allowed)
    x = segment_active(ce.fused_sequence(fr, aspect=W / H, loc=True))
    ce.sensor_frame = orig
    ctc = any(any(o["gloss"][i:i + len(tgt)] == tgt for i in range(len(o["gloss"]) - len(tgt) + 1)) for o in outs)
    best, share = m.match(x, cands, exclude_signer=r["signer"])
    recs.append(dict(tgt=" ".join(tgt), ctc=ctc, best=best, share=share, dist=m.last_dist))

imp = []
if a.words:
    files = sorted(os.listdir(a.words)); random.Random(0).shuffle(files)
    for f in files[:300]:
        d = np.load(os.path.join(a.words, f)); W, H = (int(v) for v in d["size"])
        x = segment_active(ce.fused_sequence(ce.load_frames(os.path.join(a.words, f)), aspect=W / H, loc=True))
        if x is None:
            continue
        sc = random.Random(f).choice(SCENARIOS)
        cands = [" ".join(t["gloss"]) for t in sc["turns"]]
        best, share = m.match(x, cands)
        imp.append(dict(best=best, share=share, dist=m.last_dist, target=random.Random(f + "t").choice(cands)))

gd = np.array([r["dist"] for r in recs if r["best"] == r["tgt"]])
thr = float(np.percentile(gd, 95)) if len(gd) else float("inf")
if a.set_threshold:
    z = dict(np.load(a.set_threshold)); z["max_dist"] = np.array(thr); np.savez_compressed(a.set_threshold, **z)
    print("거리 한도 저장", thr)

def ok_new(r):
    return r["ctc"] or (r["best"] == r["tgt"] and r["share"] >= m.min_share and r["dist"] <= thr)

st = defaultdict(lambda: [0, 0, 0])
for r in recs:
    for k in (r["tgt"], "전체"):
        st[k][0] += r["ctc"]; st[k][1] += ok_new(r); st[k][2] += 1
for k, (c, nw, n) in st.items():
    print(f"{k:24s} n={n:3d}  기존 {c / n:.1%}  ->  새 {nw / n:.1%}")
print(f"거리 한도 {thr:.1f} (정답 예시 거리 95%)")
if imp:
    fa = np.mean([i["best"] == i["target"] and i["share"] >= m.min_share and i["dist"] <= thr for i in imp])
    print(f"엉뚱한 동작(단어 클립 {len(imp)}개)이 목표 문장으로 통과: {fa:.1%}")
