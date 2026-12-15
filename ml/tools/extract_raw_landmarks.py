"""
영상 → 프레임별 손 좌표 원본(npz) — 학습 노트북에서 AI Hub 정면 영상을 웹캠과 같은 손 추적기로 다시 뽑을 때 쓴다
===========================================================================================================
앱(client/src/core/camera.js)과 같은 설정: MediaPipe Hands, 손 2개, modelComplexity=1, detection/tracking 0.3,
영상은 좌우 반전하지 않고 넣고 MediaPipe 손 이름을 뒤집는다 (MediaPipe 'Right' = 실제 왼손).
30fps 가 아닌 영상은 30fps 시각에 가장 가까운 프레임을 쓴다.

저장 (클립마다 <out>/<이름>.npz):
  img   (T, 2, 21, 3) float16  화면 좌표 (x,y 0~1, z)   [0]=오른손 [1]=왼손, 없으면 0
  world (T, 2, 21, 3) float16  MediaPipe world 좌표 (m)
  score (T, 2)        float16  손 신뢰도, 없으면 0
  size  (2,)          int32    영상 가로, 세로

usage:
  python ml/tools/extract_raw_landmarks.py --list clips.txt --out E:/mp_raw [--workers 4]
  clips.txt: 한 줄에 "영상경로<TAB>저장이름" (저장이름 생략 시 파일 이름)
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def _make_hands():
    import mediapipe as mp
    if hasattr(mp, "solutions"):
        return "legacy", mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                                  min_detection_confidence=0.3, min_tracking_confidence=0.3)
    raise RuntimeError("mediapipe 에 legacy solutions 가 없음: pip install mediapipe==0.10.14 (앱의 JS Hands 와 같은 모델)")


def extract(path: str) -> dict:
    import cv2
    kind, hands = _make_hands()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(3)), int(cap.get(4))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    cap.release()
    n_out = max(1, int(round(len(frames) / fps * 30)))
    idx = np.clip(np.round(np.arange(n_out) * fps / 30).astype(int), 0, len(frames) - 1)
    img = np.zeros((n_out, 2, 21, 3), np.float32)
    world = np.zeros((n_out, 2, 21, 3), np.float32)
    score = np.zeros((n_out, 2), np.float32)
    for t, k in enumerate(idx):
        rgb = cv2.cvtColor(frames[k], cv2.COLOR_BGR2RGB)
        r = hands.process(rgb)
        for i, lms in enumerate(r.multi_hand_landmarks or []):
            lab = r.multi_handedness[i].classification[0]
            side = 1 if lab.label == "Right" else 0          # 뒤집기: MediaPipe Right = 실제 왼손
            if lab.score <= score[t, side]:
                continue
            score[t, side] = lab.score
            img[t, side] = [[p.x, p.y, p.z] for p in lms.landmark]
            wl = r.multi_hand_world_landmarks[i] if r.multi_hand_world_landmarks else lms
            world[t, side] = [[p.x, p.y, p.z] for p in wl.landmark]
    hands.close()
    return {"img": img.astype(np.float16), "world": world.astype(np.float16),
            "score": score.astype(np.float16), "size": np.array([w, h], np.int32)}


def _job(args):
    src, dst = args
    if os.path.exists(dst):
        return dst, "skip"
    try:
        d = extract(src)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez_compressed(dst, **d)
        return dst, f"ok {len(d['img'])}f hands={float((d['score'] > 0).mean()):.2f}"
    except Exception as e:  # noqa: BLE001
        return dst, f"fail {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = []
    for line in open(a.list, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        parts = line.split("\t")
        src = parts[0]
        name = parts[1] if len(parts) > 1 else os.path.splitext(os.path.basename(src))[0]
        jobs.append((src, os.path.join(a.out, name + ".npz")))
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (dst, msg) in enumerate(ex.map(_job, jobs), 1):
            print(f"{i}/{len(jobs)} {os.path.basename(dst)} {msg}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
