"""
AI Hub 수어 영상(mp4) → MediaPipe Hands 로 실시간 웹캠과 똑같은 136-D 특징 추출
==============================================================================
실시간 경로(client/src/core/camera.js + server/app/services/sync/fusion.py)를 그대로 흉내 낸다.
  - MediaPipe Hands (legacy solution), maxNumHands=2, modelComplexity=1, detection/tracking 0.3
  - 영상은 좌우 반전하지 않고 넣고, MediaPipe 손 이름(Right/Left)을 뒤집는다 (camera.js 377b139)
  - world_landmarks 사용, 손목 원점 + |p9| 로 나눔, flex 5 는 정규화 좌표에서 관절각
  - 안 보이는 손: 0.5초 이내면 마지막 모양, 그 밖엔 rest_pose.json, 두 손 다 없으면 0
출력: (T, 136) float32 — 전체 영상. morpheme 구간 자르기는 호출하는 쪽에서.

usage (단독 테스트): python extract_mediapipe_video.py VIDEO.mp4 OUT.npy [rest_pose.json]
"""
from __future__ import annotations

import json
import sys
from typing import Optional

import cv2
import numpy as np

FINGER_CHAINS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]


def _normalize(pts: np.ndarray) -> np.ndarray:
    a = pts - pts[0]
    return (a / (float(np.linalg.norm(a[9])) + 1e-6)).astype(np.float32)


def _flex(pts: np.ndarray) -> np.ndarray:
    out = []
    for ch in FINGER_CHAINS:
        ang = []
        for i in range(1, len(ch) - 1):
            a = pts[ch[i - 1]] - pts[ch[i]]
            b = pts[ch[i + 1]] - pts[ch[i]]
            c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            ang.append(np.arccos(np.clip(c, -1.0, 1.0)))
        out.append(float(np.clip(1.0 - np.mean(ang) / np.pi, 0.0, 1.0)))
    return np.array(out, np.float32)


def load_rest(path: Optional[str]):
    if not path:
        return None
    d = json.load(open(path, encoding="utf-8"))
    return ([np.array(d["right"], np.float32), np.array(d["left"], np.float32)],
            [np.array(d["flex_right"], np.float32), np.array(d["flex_left"], np.float32)])


class Extractor:
    def __init__(self, rest=None, max_width: int = 960):
        import mediapipe as mp
        self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                              min_detection_confidence=0.3, min_tracking_confidence=0.3)
        self.rest = rest
        self.max_width = max_width

    def reset(self):
        # 클립마다 트래킹 상태 초기화 (이전 영상 손이 이어지지 않게)
        import mediapipe as mp
        self.hands.close()
        self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                              min_detection_confidence=0.3, min_tracking_confidence=0.3)

    def video(self, path: str):
        """→ (feat (T,136), fps, seen (T,2) bool)"""
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        feats, seen_all = [], []
        last = [None, None]
        t = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > self.max_width:
                frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
            res = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            v = np.zeros(126, np.float32)
            f = np.zeros(10, np.float32)
            seen = [False, False]
            score = [0.0, 0.0]
            if res.multi_hand_world_landmarks:
                for i, wl in enumerate(res.multi_hand_world_landmarks):
                    mp_label = res.multi_handedness[i].classification[0].label
                    sc = res.multi_handedness[i].classification[0].score
                    k = 1 if mp_label == "Right" else 0       # 'Right' → 실제 왼손(칸 1), 'Left' → 오른손(칸 0)
                    if seen[k] and sc <= score[k]:
                        continue                                # 같은 손 두 번이면 점수 높은 쪽 (JS 는 뒤에 온 것)
                    pts = _normalize(np.array([[p.x, p.y, p.z] for p in wl.landmark], np.float32))
                    v[k * 63:(k + 1) * 63] = pts.reshape(-1)
                    f[k * 5:(k + 1) * 5] = _flex(pts)
                    seen[k] = True; score[k] = sc
            ts = t / fps
            for k in (0, 1):
                if seen[k]:
                    last[k] = (ts, v[k * 63:(k + 1) * 63].copy(), f[k * 5:(k + 1) * 5].copy())
            if any(seen):
                for k in (0, 1):
                    if seen[k]:
                        continue
                    if last[k] is not None and ts - last[k][0] <= 0.5:
                        v[k * 63:(k + 1) * 63], f[k * 5:(k + 1) * 5] = last[k][1], last[k][2]
                    elif self.rest is not None:
                        v[k * 63:(k + 1) * 63] = self.rest[0][k]
                        f[k * 5:(k + 1) * 5] = self.rest[1][k]
            feats.append(np.concatenate([v, f]))
            seen_all.append(seen)
            t += 1
        cap.release()
        if not feats:
            return None, fps, None
        return np.stack(feats).astype(np.float32), fps, np.array(seen_all, bool)


if __name__ == "__main__":
    ex = Extractor(load_rest(sys.argv[3] if len(sys.argv) > 3 else None))
    arr, fps, seen = ex.video(sys.argv[1])
    np.save(sys.argv[2], arr)
    print(arr.shape, fps, "seen R/L:", seen.mean(0))
