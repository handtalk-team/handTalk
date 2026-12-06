"""단어·문장 모델을 깨끗한 입력 vs 웹캠 흉내 입력(webcam_augment)으로 평가. usage: eval_webcam.py WORD_PT SENT_PT TAG"""
import json, random, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, r"C:\repos\handTalk-git")
torch.set_num_threads(4)
from ml.training.dataset import _load_vocab, _load_raw, _pad_or_trim, add_velocity, webcam_augment
from ml.training.model import SignRecognizer
from ml.training.train import D_MODEL, DIM_FF, DROPOUT, INPUT_DIM, NHEAD, NUM_LAYERS
from ml.training.train_sentence import SentenceRecognizer, load_labels, build_vocab, greedy_decode, edit_distance, MAX_T

word_pt, sent_pt, tag = sys.argv[1], sys.argv[2], sys.argv[3]
res = {"tag": tag}

# 단어: AI Hub Validation(REAL17·18)+합성 테스트 3000클립
vocab = _load_vocab(Path(r"E:\handtalk_data\npy_train"))
T = Path(r"E:\handtalk_data\npy_test")
files = [(p, i) for l, i in vocab.items() if (T / l).exists() for p in (T / l).glob("*.npy")]
random.Random(0).shuffle(files); files = files[:3000]
wm = SignRecognizer(input_dim=INPUT_DIM, d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS,
                    dim_ff=DIM_FF, num_classes=len(vocab), dropout=DROPOUT)
wm.load_state_dict(torch.load(word_pt, map_location="cpu")); wm.eval()
for mode in ("clean", "webcam"):
    random.seed(1); np.random.seed(1)
    c1 = 0
    with torch.no_grad():
        for k in range(0, len(files), 64):
            b = files[k:k + 64]
            xs = []
            for p, _ in b:
                s = _load_raw(p)
                if mode == "webcam":
                    s = webcam_augment(s)
                xs.append(add_velocity(_pad_or_trim(s, 60)))
            pred = wm(torch.from_numpy(np.stack(xs))).argmax(1).numpy()
            c1 += int((pred == np.array([y for _, y in b])).sum())
    res[f"word_top1_{mode}"] = round(c1 / len(files), 4)
    print(tag, "word", mode, res[f"word_top1_{mode}"], flush=True)

# 문장: REAL17·18 정면 클립 2000개
D = Path(r"E:\handtalk_data\sentence")
rows_all = load_labels(D)
gl = build_vocab(rows_all); g2i = {g: i + 1 for i, g in enumerate(gl)}
rows = [r for r in rows_all if r["signer"] in ("REAL17", "REAL18") and r["view"] == "F"]
random.Random(0).shuffle(rows); rows = rows[:2000]
sm = SentenceRecognizer(len(gl)); sm.load_state_dict(torch.load(sent_pt, map_location="cpu")); sm.eval()
for mode in ("clean", "webcam"):
    random.seed(1); np.random.seed(1)
    err = tok = exact = 0
    with torch.no_grad():
        for r in rows:
            a = np.load(D / "npy" / f"{r['clip']}.npy").astype("float32")
            if mode == "webcam":
                a = webcam_augment(a)
            a = a[::2][:MAX_T]
            v = np.zeros_like(a); v[1:] = a[1:] - a[:-1]
            x = torch.from_numpy(np.concatenate([a, v], 1)[None])
            hyp = greedy_decode(sm(x), torch.tensor([x.shape[1]]))[0]
            ref = [g2i[g] for g in r["glosses"]]
            e = edit_distance(hyp, ref); err += e; tok += len(ref); exact += e == 0
    res[f"sent_acc_{mode}"] = round(exact / len(rows), 4); res[f"sent_wer_{mode}"] = round(err / tok, 4)
    print(tag, "sentence", mode, res[f"sent_acc_{mode}"], res[f"sent_wer_{mode}"], flush=True)

with open(r"E:\handtalk_data\logs\eval_webcam.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(res, ensure_ascii=False) + "\n")
