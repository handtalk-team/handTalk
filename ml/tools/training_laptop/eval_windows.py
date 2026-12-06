"""usage: eval_windows.py MODEL.onnx LABELS.txt WIN_DIR  -> global & within-deck top-1 on webcam windows"""
import sys, glob, os, json, collections
import numpy as np, onnxruntime as ort
onnx_p, lab_p, wdir = sys.argv[1:4]
labels = [l.rstrip("\n").lstrip("﻿") for l in open(lab_p, encoding="utf-8")]
idx = {l: i for i, l in enumerate(labels)}
deck = ["감사", "죄송", "괜찮다", "좋다", "싫다"]
di = [idx[w] for w in deck]
s = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])
iname = s.get_inputs()[0].name
g = d = n = 0; conf = collections.Counter(); per = collections.defaultdict(lambda: [0, 0])
for f in sorted(glob.glob(os.path.join(wdir, "*.npy"))):
    w = os.path.basename(f)[:-4].split("_", 1)[1]
    x = np.load(f).astype(np.float32)[None]
    lg = s.run(None, {iname: x})[0][0]
    p = int(lg.argmax()); pd = deck[int(np.argmax(lg[di]))]
    g += labels[p] == w; d += pd == w; n += 1
    per[w][0] += pd == w; per[w][1] += 1
    conf[(w, labels[p])] += 1
res = {"model": onnx_p, "n": n, "global_top1": round(g / n, 3), "deck_top1": round(d / n, 3),
       "per_word_deck": {k: f"{a}/{b}" for k, (a, b) in per.items()},
       "top_confusions": [f"{a}->{b} x{c}" for (a, b), c in conf.most_common(8)]}
print(json.dumps(res, ensure_ascii=False))
