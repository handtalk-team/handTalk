"""
카메라 전용 단어 인식기 (웹캠 MediaPipe 좌표로 학습)
=====================================================
기존 단어 모델은 AI Hub OpenPose 3D 좌표로 학습해 웹캠(MediaPipe)과 좌표 모양이 달랐다.
이 모델은 AI Hub 정면 영상을 앱과 같은 MediaPipe Hands 로 다시 뽑은 좌표(ml/tools/extract_raw_landmarks.py)로 학습한다.
그리고 기존 피처(손 모양 136)에 '손이 화면 어디에 있는지'(손목 위치·손 크기)를 더한다. 손목 원점 정규화 때문에
기존 피처에는 위치 정보가 없어 얼굴 앞/가슴 앞처럼 위치만 다른 단어를 구별하기 어려웠다.

프레임 피처 (camera_features): 서버 fusion 의 136 + 손마다 [x, y, 크기, 보임] 4 × 2 = 144, 속도 붙여 288.
창: 서버 엔진과 같이 움직임이 시작된 뒤 60프레임(30fps, 2초).

usage (server/ 기준 경로 사용, mlenv 같은 torch 환경):
  python ml/training/train_camera_words.py build --raw D:/mp_raw --csv D:/mp_raw/clips.csv --out D:/camwords.npz
  python ml/training/train_camera_words.py train --data D:/camwords.npz --test_signers REAL17,REAL18 --out D:/cam_model
  python ml/training/train_camera_words.py train --data D:/camwords.npz --test_signers none --out D:/cam_model_all --export
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "server"))

WIN = 60
LOC_DIM = 8
FEAT = 136 + LOC_DIM


def camera_features(frames, aspect: float) -> np.ndarray:
    """서버 fusion 과 똑같이 (fusion.py loc_features): 손 모양 136 + 손 위치 8"""
    from camera_eval import fused_sequence
    return fused_sequence(frames, aspect=aspect, loc=True)


def add_velocity(x: np.ndarray) -> np.ndarray:
    v = np.zeros_like(x)
    v[1:] = x[1:] - x[:-1]
    return np.concatenate([x, v], 1)


def motion_start(x: np.ndarray, thr: float = 0.010) -> int:
    """서버 엔진처럼: 손 좌표(126) 프레임 간 변화가 thr 을 넘는 첫 프레임"""
    d = np.linalg.norm(np.diff(x[:, :126], axis=0), axis=1)
    idx = np.nonzero(d > thr)[0]
    return int(idx[0]) + 1 if len(idx) else 0


def window_at(x: np.ndarray, s: int) -> np.ndarray:
    """s 부터 60프레임 (모자라면 마지막 프레임 반복 = 서버 _onnx_infer 와 같음)"""
    w = x[max(0, s):max(0, s) + WIN]
    if len(w) == 0:
        w = x[-1:]
    if len(w) < WIN:
        w = np.concatenate([w, np.repeat(w[-1:], WIN - len(w), 0)])
    return w


# ───────────────────────── build ─────────────────────────

def cmd_build(a):
    from camera_eval import load_frames
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    X, meta = [], []
    for k, r in enumerate(rows):
        p = os.path.join(a.raw, r["name"] + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        W, H = (int(v) for v in d["size"]) if "size" in d else (1920, 1080)
        frames = load_frames(p)
        if not frames:
            continue
        x = camera_features(frames, W / max(H, 1))
        s0 = float(r.get("start_sec") or 0)
        s1 = float(r.get("end_sec") or len(x) / 30)
        X.append(x)
        meta.append({"name": r["name"], "word": r["word"], "signer": r["signer"], "start": s0, "end": s1})
        if k % 100 == 0:
            print(f"{k}/{len(rows)} {r['name']} {x.shape}", flush=True)
    lens = np.array([len(x) for x in X])
    np.savez_compressed(a.out, X=np.concatenate(X), lens=lens, meta=json.dumps(meta, ensure_ascii=False))
    print("saved", a.out, len(X), "clips")


def load_data(path):
    d = np.load(path, allow_pickle=False)
    X, lens, meta = d["X"], d["lens"], json.loads(str(d["meta"]))
    off = np.concatenate([[0], np.cumsum(lens)])
    return [X[off[i]:off[i + 1]] for i in range(len(lens))], meta


# ───────────────────────── model ─────────────────────────

def make_model(num_classes, d_model=160, layers=3, dropout=0.3):
    import torch
    import torch.nn as nn

    class CamWordNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(FEAT * 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
            self.pe = nn.Parameter(torch.zeros(1, WIN, d_model))
            enc = nn.TransformerEncoderLayer(d_model, 4, d_model * 2, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

        def forward(self, x):
            h = self.enc(self.inp(x) + self.pe[:, :x.shape[1]])
            return self.head(h.mean(1))

    return CamWordNet()


def _rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (Rz @ Ry @ Rx).astype(np.float32)


def augment(w: np.ndarray) -> np.ndarray:
    """사람·카메라 차이 흉내: 손 회전·크기, 화면 위치 이동·확대, 시간 늘이기, 손 놓침"""
    w = w.copy()
    T = len(w)
    for h in range(2):
        sl = slice(h * 63, (h + 1) * 63)
        pts = w[:, sl].reshape(T, 21, 3)
        present = np.abs(pts).sum((1, 2)) > 0
        R = _rot(*np.radians(np.random.uniform(-15, 15, 3)))
        pts = pts @ R.T * np.random.uniform(0.9, 1.1)
        pts += np.random.normal(0, 0.02, pts.shape)
        pts[~present] = 0
        w[:, sl] = pts.reshape(T, 63)
    # 화면 위치: 사람마다 앉은 위치·거리가 다르다
    sc = np.random.uniform(0.75, 1.3)
    dx, dy = np.random.uniform(-0.12, 0.12), np.random.uniform(-0.1, 0.1)
    for h in range(2):
        b = 136 + h * 4
        vis = w[:, b + 3] > 0
        w[vis, b] = w[vis, b] * sc + dx
        w[vis, b + 1] = w[vis, b + 1] * sc + dy
        w[vis, b + 2] = w[vis, b + 2] * sc
    # 시간: 0.8~1.25배 속도
    r = np.random.uniform(0.8, 1.25)
    idx = np.clip(np.round(np.arange(T) * r).astype(int), 0, T - 1)
    w = w[idx]
    return w


_REST = None


def _rest():
    """서버 fusion 과 같은 쉬는 손: 모양(rest_pose.json) + 화면 자리(REST_LOC)"""
    global _REST
    if _REST is None:
        # server/app/services/sync/fusion.py REST_LOC 와 같은 값 (학습 환경에는 서버 패키지가 없어서 복사)
        REST_LOC = [np.array([-0.184, 0.350, 0.065, 1.0], np.float32), np.array([0.191, 0.343, 0.065, 1.0], np.float32)]
        d = json.load(open(os.path.join(HERE, "..", "..", "server", "ml", "models", "rest_pose.json"), encoding="utf-8"))
        _REST = ([np.asarray(d["right"], np.float32), np.asarray(d["left"], np.float32)],
                 [np.asarray(d["flex_right"], np.float32), np.asarray(d["flex_left"], np.float32)], REST_LOC)
    return _REST


def out_of_frame(w: np.ndarray) -> np.ndarray:
    """웹캠에서는 쉬는 손·내린 손이 화면 밖으로 나간다 (AI Hub 는 늘 화면 안). 서버가 그 손을 채우는 방식 그대로 흉내"""
    hands, flex, loc = _rest()
    T = len(w)
    w = w.copy()
    if random.random() < 0.5:                       # 한 손이 내내 또는 앞/뒤 일부 화면 밖
        h = 1 if random.random() < 0.7 else 0
        if random.random() < 0.5:
            sl = slice(0, T)
        else:
            k = random.randint(5, T // 2)
            sl = slice(0, k) if random.random() < 0.5 else slice(T - k, T)
        w[sl, h * 63:(h + 1) * 63] = hands[h]
        w[sl, 126 + h * 5:126 + (h + 1) * 5] = flex[h]
        w[sl, 136 + h * 4:136 + (h + 1) * 4] = loc[h]
    if random.random() < 0.3:                       # 끝에서 두 손 다 내림 → 0
        k = random.randint(3, T // 3)
        w[T - k:] = 0
    return w


def sample_window(x, m, train: bool):
    s = motion_start(x)
    if train:
        s = int(np.clip(s + np.random.randint(-8, 10), 0, max(0, len(x) - 10)))
    w = window_at(x, s)
    if train:
        w = augment(out_of_frame(w))
    return add_velocity(w)


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    X, meta = load_data(a.data)
    words = sorted({m["word"] for m in meta})
    w2i = {w: i for i, w in enumerate(words)}
    test_s = set() if a.test_signers == "none" else set(a.test_signers.split(","))
    tr = [i for i, m in enumerate(meta) if m["signer"] not in test_s]
    te = [i for i, m in enumerate(meta) if m["signer"] in test_s]
    print(f"words {len(words)}  train {len(tr)}  test {len(te)}  test_signers {sorted(test_s)}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 정규화 통계 (학습 세트)
    allf = np.concatenate([sample_window(X[i], meta[i], True) for i in tr])
    mu, sd = allf.mean(0), np.maximum(allf.std(0), 0.05)   # 거의 안 변하는 값이 웹캠에서 튀지 않게
    model = make_model(len(words)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * max(1, len(tr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    mu_t, sd_t = torch.tensor(mu, device=dev), torch.tensor(sd, device=dev)

    def batch(idx, train):
        xb = np.stack([sample_window(X[i], meta[i], train) for i in idx])
        yb = np.array([w2i[meta[i]["word"]] for i in idx])
        return (torch.tensor(xb, device=dev) - mu_t) / sd_t, torch.tensor(yb, device=dev)

    def evaluate(idx):
        model.eval()
        P = []
        with torch.no_grad():
            for k in range(0, len(idx), 256):
                xb, _ = batch(idx[k:k + 256], False)
                P.append(torch.softmax(model(xb), -1).cpu().numpy())
        model.train()
        return np.concatenate(P) if P else np.zeros((0, len(words)))

    for ep in range(a.epochs):
        random.shuffle(tr)
        tot = 0.0
        for k in range(0, len(tr) - a.bs + 1, a.bs):
            xb, yb = batch(tr[k:k + a.bs], True)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss)
        msg = f"ep {ep + 1} loss {tot / max(1, len(tr) // a.bs):.3f}"
        if te and (ep + 1) % 5 == 0:
            P = evaluate(te)
            y = np.array([w2i[meta[i]["word"]] for i in te])
            msg += f"  test top1 {(P.argmax(1) == y).mean():.3f}"
        print(msg, flush=True)

    os.makedirs(a.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
    json.dump({"words": words, "mu": mu.tolist(), "sd": sd.tolist(), "win": WIN, "feat": FEAT,
               "test_signers": sorted(test_s), "deck_margin": a.deck_margin},
              open(os.path.join(a.out, "camera_words.json"), "w", encoding="utf-8"), ensure_ascii=False)
    if te:
        P = evaluate(te)
        np.savez(os.path.join(a.out, "test_probs.npz"), P=P, idx=np.array(te))
    if a.export:
        model.eval().cpu()
        dummy = torch.zeros(1, WIN, FEAT * 2)
        torch.onnx.export(model, dummy, os.path.join(a.out, "camera_words.onnx"), input_names=["input"],
                          output_names=["logits"], opset_version=17, dynamo=False)
        print("exported", os.path.join(a.out, "camera_words.onnx"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--raw", required=True); b.add_argument("--csv", required=True)
    b.add_argument("--out", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--test_signers", default="REAL17,REAL18"); t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--bs", type=int, default=64); t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--export", action="store_true"); t.add_argument("--deck_margin", type=float, default=1.0)
    a = ap.parse_args()
    {"build": cmd_build, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
