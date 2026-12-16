"""
Sensor Fusion & Temporal Synchronisation Module
================================================

Problem
-------
Camera runs at ~30 fps (33 ms intervals).
BLE glove runs at ~50 Hz (20 ms intervals).
They are independent clocks — we must align them onto a single time axis
before feeding the recognition model.

Approach
--------
1.  Every SensorFrame carries a Unix timestamp assigned by the client.
2.  The fusion module maintains a sorted deque of VisionSnapshot and
    GloveSnapshot objects indexed by timestamp.
3.  For each new camera frame we find the closest glove packet (within
    MAX_GLOVE_LAG_S seconds) and pair them.  If no glove packet is
    available we use the last known glove state (hold-last-value).
4.  Feature-level fusion: vision → 126-D vector (양손), glove → 14-D vector,
    concatenated → 140-D fused vector.
5.  Dynamic weighting: confidence scores gate each modality's contribution.
    If vision confidence < VISION_MIN we zero-pad vision features so the
    model learns not to rely on them.  Same for glove.
6.  The fused frames are pushed into a fixed-size sliding window.
    Once full, the window numpy array is handed to the recogniser.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import functools
import json
import os
import numpy as np

from app.core.config import get_settings
from app.models.schemas.sensor import GloveData, SensorFrame, VisionData

settings = get_settings()

VISION_DIM_PER_HAND = 63   # 21 landmarks × 3 (x, y, z)
VISION_DIM = 126           # 양손: 63 × 2
FLEX_DIM   = 5             # per hand
FUSED_DIM  = VISION_DIM + FLEX_DIM * 2   # 136
LOC_DIM    = 8                           # 손마다 화면 위치 x, y, 크기, 보임
# AI Hub 수어자가 손을 내리고 쉴 때 화면 위치 (정면 영상 MediaPipe, 클립 첫 프레임 중앙값). 웹캠 밖으로 내린 손은 이 자리로 본다
# (학습 데이터에는 쉬는 손도 늘 화면 안에 있어 '안 보임'이 없다 — 손 모양을 rest_pose 로 채우는 것과 같은 이유)
REST_LOC = [np.array([-0.184, 0.350, 0.065, 1.0], np.float32), np.array([0.191, 0.343, 0.065, 1.0], np.float32)]

# MediaPipe hand landmark finger chains (for flex synthesis)
_FINGER_CHAINS = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
]


@dataclass
class FusedFrame:
    timestamp: float
    vision_features: np.ndarray      # shape (VISION_DIM,)   = 126
    flex_features: np.ndarray        # shape (FLEX_DIM*2,)   = 10
    fused_features: np.ndarray       # shape (FUSED_DIM,)    = 136
    vision_weight: float             # 0.0 – 1.0
    glove_weight: float              # 0.0 – 1.0
    vision_confidence: float
    glove_confidence: float
    glove_is_mock: bool = False
    # 손마다 [화면 x, 화면 y, 손 크기, 보임] (camera_words.py 가 쓴다). 손목 원점 정규화로 사라지는 '손이 어디 있는지'
    loc_features: np.ndarray = None



@functools.lru_cache(maxsize=1)
def _rest_pose() -> Optional[dict]:
    """AI Hub 수어자가 손을 내리고 쉬는 모양 (손목 기준 정규화 좌표). 시연 묶음의 ml/models/rest_pose.json"""
    path = os.path.join(os.path.dirname(settings.ONNX_MODEL_PATH), "rest_pose.json")
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return {"hands": [np.asarray(d["right"], np.float32), np.asarray(d["left"], np.float32)],
                "flex": [np.asarray(d["flex_right"], np.float32), np.asarray(d["flex_left"], np.float32)]}
    except (OSError, ValueError, KeyError):
        return None


class SensorFusionModule:
    """
    Thread-safe sensor fusion for one WebSocket session.
    One instance per connected client.
    """

    def __init__(self) -> None:
        self._window: Deque[FusedFrame] = deque(maxlen=settings.WINDOW_SIZE)
        self._last_hand = [None, None]   # 손마다 (시각, 63 좌표, 5 굽힘) — 잠깐 놓친 손을 이어 붙인다
        self._last_loc = [None, None]    # 손마다 (시각, [x, y, 크기, 1])

    # ─────────────────────── public API ─────────────────────────

    def push_frame(self, frame: SensorFrame) -> FusedFrame:
        """
        Ingest one SensorFrame, fuse it, append to the sliding window,
        and return the resulting FusedFrame.
        """
        vision_feat, v_conf = self._extract_vision(frame.camera, frame.camera_left)
        flex_feat, g_conf, is_mock = self._extract_flex(
            frame.glove, frame.glove_left, frame.camera, frame.camera_left
        )

        v_w, g_w = self._compute_weights(v_conf, g_conf)

        if v_conf < settings.VISION_CONFIDENCE_MIN:
            vision_feat = np.zeros(VISION_DIM, dtype=np.float32)

        fused = self._fill_missing_hand(vision_feat, flex_feat, frame.timestamp)

        ff = FusedFrame(
            timestamp=frame.timestamp,
            vision_features=vision_feat,
            flex_features=flex_feat,
            fused_features=fused,
            vision_weight=v_w,
            glove_weight=g_w,
            vision_confidence=v_conf,
            glove_confidence=g_conf,
            glove_is_mock=is_mock,
            loc_features=self._loc(frame.camera, frame.camera_left, frame.timestamp,
                                   ok=v_conf >= settings.VISION_CONFIDENCE_MIN),
        )
        self._window.append(ff)
        return ff

    @property
    def window_full(self) -> bool:
        return len(self._window) >= settings.MIN_WINDOW_FRAMES

    def get_window_array(self) -> Optional[np.ndarray]:
        """
        Return the sliding window as (T, FUSED_DIM*2) with velocity appended.
        Matches the 272D input the model was trained on.
        """
        if not self.window_full:
            return None
        arr = np.array([f.fused_features for f in self._window], dtype=np.float32)
        vel = np.zeros_like(arr)
        vel[1:] = arr[1:] - arr[:-1]
        return np.concatenate([arr, vel], axis=1)

    def get_camera_window(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """(T, 144) = 손 모양 136 + 손 위치 8, 그리고 프레임 시각 (T,). 카메라 전용 단어 인식기(camera_words.py) 입력"""
        if not self._window:
            return None, None
        arr = np.array([np.concatenate([f.fused_features, f.loc_features if f.loc_features is not None
                                        else np.zeros(LOC_DIM, np.float32)]) for f in self._window], dtype=np.float32)
        return arr, np.array([f.timestamp for f in self._window], dtype=np.float64)

    def get_confidence_summary(self) -> dict:
        """Average modal confidences over the last 10 frames."""
        recent = list(self._window)[-10:] if self._window else []
        if not recent:
            return {"vision": 0.0, "glove": 0.0}
        return {
            "vision": float(np.mean([f.vision_confidence for f in recent])),
            "glove": float(np.mean([f.glove_confidence for f in recent])),
        }

    def reset(self) -> None:
        self._window.clear()

    # ─────────────────────── internals ──────────────────────────

    def _fill_missing_hand(self, vision: np.ndarray, flex: np.ndarray, ts: float) -> np.ndarray:
        """
        모델 입력에서 안 보이는 손을 0 대신 채운다.
        학습 데이터(AI Hub 3D)에는 쉬고 있는 손까지 늘 양손이 다 있어서, 웹캠 화면 밖으로 내린 손을 0 으로 넣으면
        한 손 수어도 확신이 거의 0 으로 떨어진다 (AI Hub 클립으로 실측: '아프다' 2등 p=0.03 → 쉬는 손으로 채우면 1등 p=0.89).
        잠깐 놓친 손(0.5초 이내)은 마지막 모양을, 그 밖에는 AI Hub 의 쉬는 손 모양(ml/models/rest_pose.json)을 넣는다.
        두 손 다 안 보이면 그대로 0 (수어를 하지 않는 중).
        """
        v = vision.copy()
        f = flex.copy()
        seen = [bool(np.abs(v[i * 63:(i + 1) * 63]).sum() > 0) for i in (0, 1)]
        for i in (0, 1):
            if seen[i]:
                self._last_hand[i] = (ts, v[i * 63:(i + 1) * 63].copy(), f[i * 5:(i + 1) * 5].copy())
        if any(seen):
            rest = _rest_pose()
            for i in (0, 1):
                if seen[i]:
                    continue
                last = self._last_hand[i]
                if last is not None and ts - last[0] <= 0.5:
                    v[i * 63:(i + 1) * 63], f[i * 5:(i + 1) * 5] = last[1], last[2]
                elif rest is not None:
                    v[i * 63:(i + 1) * 63] = rest["hands"][i]
                    if not np.abs(f[i * 5:(i + 1) * 5]).sum():
                        f[i * 5:(i + 1) * 5] = rest["flex"][i]
        return np.concatenate([v, f]).astype(np.float32)

    def _loc(self, right: Optional[VisionData], left: Optional[VisionData], ts: float, ok: bool = True) -> np.ndarray:
        """손마다 [x, y, 크기, 보임]: 화면 좌표 손목 위치(가운데 0, 세로 길이 단위), 손목→중지 뿌리 길이.
        잠깐(0.5초 이내) 놓친 손은 마지막 값, 그 밖엔 0."""
        out = np.zeros(LOC_DIM, dtype=np.float32)
        have = [False, False]
        for i, v in enumerate((right, left)):
            if v is not None and ok and v.landmarks:
                a = float(v.aspect or 4.0 / 3.0)
                w, m = v.landmarks[0], v.landmarks[9]
                self._last_loc[i] = (ts, np.array([(w.x - 0.5) * a, w.y - 0.5,
                                                   float(np.hypot((m.x - w.x) * a, m.y - w.y)), 1.0], np.float32))
            last = self._last_loc[i]
            if last is not None and ts - last[0] <= 0.5:
                out[i * 4:(i + 1) * 4] = last[1]
                have[i] = True
        if any(have):
            for i in (0, 1):
                if not have[i]:
                    out[i * 4:(i + 1) * 4] = REST_LOC[i]
        return out

    def _extract_vision(
        self,
        right: Optional[VisionData],
        left: Optional[VisionData],
    ) -> Tuple[np.ndarray, float]:
        right_feat, r_conf = self._extract_one_hand(right)
        left_feat, l_conf  = self._extract_one_hand(left)
        combined = np.concatenate([right_feat, left_feat]).astype(np.float32)
        confidence = max(r_conf, l_conf)
        return combined, confidence

    def _extract_one_hand(
        self, vision: Optional[VisionData]
    ) -> Tuple[np.ndarray, float]:
        if vision is None:
            return np.zeros(VISION_DIM_PER_HAND, dtype=np.float32), 0.0

        # Use world landmarks (metric, hand-centric) for position invariance.
        # Fall back to image landmarks if world not provided.
        source = vision.world_landmarks if vision.world_landmarks else vision.landmarks
        arr = np.array([[lm.x, lm.y, lm.z] for lm in source], dtype=np.float32)

        # Wrist-center + scale normalise (mirrors extract_landmarks.py)
        arr -= arr[0]
        scale = float(np.linalg.norm(arr[9])) + 1e-6
        arr /= scale

        return arr.flatten(), float(vision.confidence)

    def _extract_flex(
        self,
        glove_right: Optional[GloveData],
        glove_left: Optional[GloveData],
        vision_right: Optional[VisionData],
        vision_left: Optional[VisionData],
    ) -> Tuple[np.ndarray, float, bool]:
        """
        Build a (10,) flex feature vector:  [right×5, left×5].

        Priority:
          1. Real glove data (ble_quality > 0.1)
          2. Synthetic flex estimated from world landmarks
          3. Zeros (no hand visible)
        """
        r_flex, r_quality, r_mock = self._flex_one_hand(glove_right, vision_right)
        l_flex, l_quality, l_mock = self._flex_one_hand(glove_left,  vision_left)

        flex_feat = np.concatenate([r_flex, l_flex]).astype(np.float32)
        quality   = max(r_quality, l_quality)
        is_mock   = r_mock and l_mock
        return flex_feat, quality, is_mock

    def _flex_one_hand(
        self,
        glove: Optional[GloveData],
        vision: Optional[VisionData],
    ) -> Tuple[np.ndarray, float, bool]:
        # 1. Real glove
        if glove is not None and glove.ble_quality > 0.1:
            return (
                np.array(glove.flex, dtype=np.float32),
                float(glove.ble_quality),
                False,
            )
        # 2. Synthesise from world landmarks
        if vision is not None:
            source = vision.world_landmarks if vision.world_landmarks else vision.landmarks
            arr = np.array([[lm.x, lm.y, lm.z] for lm in source], dtype=np.float32)
            arr -= arr[0]
            scale = float(np.linalg.norm(arr[9])) + 1e-6
            arr /= scale
            return self._estimate_flex(arr), 0.5, True
        # 3. No data
        return np.zeros(FLEX_DIM, dtype=np.float32), 0.0, True

    @staticmethod
    def _estimate_flex(pts_21x3: np.ndarray) -> np.ndarray:
        """Estimate per-finger flex ∈ [0,1] from normalised world landmarks."""
        flex = []
        for chain in _FINGER_CHAINS:
            angles = []
            for i in range(1, len(chain) - 1):
                a = pts_21x3[chain[i - 1]] - pts_21x3[chain[i]]
                b = pts_21x3[chain[i + 1]] - pts_21x3[chain[i]]
                denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-8
                cos_a = float(np.dot(a, b) / denom)
                angles.append(np.arccos(np.clip(cos_a, -1.0, 1.0)))
            mean_angle = float(np.mean(angles))
            flex.append(float(np.clip(1.0 - mean_angle / np.pi, 0.0, 1.0)))
        return np.array(flex, dtype=np.float32)

    @staticmethod
    def _compute_weights(v_conf: float, g_conf: float) -> Tuple[float, float]:
        """
        Derive normalised fusion weights from raw confidence scores.
        When both modalities are bad the weights are equal (0.5 / 0.5).
        """
        v_min = settings.VISION_CONFIDENCE_MIN
        g_min = settings.GLOVE_QUALITY_MIN

        v_eff = max(0.0, v_conf - v_min) / (1.0 - v_min + 1e-9)
        g_eff = max(0.0, g_conf - g_min) / (1.0 - g_min + 1e-9)

        total = v_eff + g_eff
        if total < 1e-9:
            return 0.5, 0.5

        return v_eff / total, g_eff / total
