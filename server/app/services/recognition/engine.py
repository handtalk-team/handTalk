"""
Hybrid Sign Language Recognition Engine
========================================

Inference priority
------------------
1. ONNX model  — when ml/models/sign_recognizer.onnx exists (trained)
2. Vision-based heuristic  — landmark geometry (no glove required)
3. Glove+Vision rule-based — flex sensor fallback (when glove is connected)

Sign vocabulary (MVP — hospital scenario)
-----------------------------------------
0  안녕하세요  hello / greeting
1  감사합니다  thank you
2  아프다      it hurts / pain
3  약           medicine
4  의사         doctor
5  간호사      nurse
6  도와주세요  please help me
7  화장실      toilet
8  물           water
9  괜찮아요   I'm okay
10 좋아요     thumbs up
11 브이        V / peace sign
"""

from __future__ import annotations

import logging
import os
import time
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np

from app.core.config import get_settings
from app.models.schemas.ws_messages import ModalityWeights, RecognitionResult
from app.services.sync.fusion import FusedFrame, SensorFusionModule

logger = logging.getLogger(__name__)
settings = get_settings()

def _load_vocab() -> Dict[int, str]:
    labels_path = os.path.join(os.path.dirname(settings.ONNX_MODEL_PATH), "labels.txt")
    if os.path.exists(labels_path):
        with open(labels_path, encoding="utf-8") as f:
            labels = [l.strip() for l in f if l.strip()]
        logger.info("SIGN_VOCAB loaded from %s: %s", labels_path, labels)
        return {i: l for i, l in enumerate(labels)}
    return {0: "안녕하세요", 1: "좋아요", 2: "브이"}

SIGN_VOCAB: Dict[int, str] = _load_vocab()
VOCAB_INDEX: Dict[str, int] = {v: k for k, v in SIGN_VOCAB.items()}
NUM_CLASSES = len(SIGN_VOCAB)


class _GestureState(Enum):
    IDLE = "idle"
    ACCUMULATING = "accumulating"
    COOLDOWN = "cooldown"


# MediaPipe hand landmark indices
_TIPS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky tips
_PIPS = [3, 6, 10, 14, 18]   # IP/PIP joints (one below each tip)


class HybridRecognitionEngine:
    """One instance per WebSocket session. Not thread-safe."""

    COOLDOWN_S: float = 2.5              # 인식 후 재인식 방지 대기 시간
    MIN_MOTION_FRAMES: int = 10         # 최소 이만큼 움직임이 있어야 진짜 수어 (노이즈 거름)
    MOTION_THRESHOLD_GYRO: float = 0.02
    MOTION_THRESHOLD_VISION: float = 0.010

    def __init__(self) -> None:
        self._fusion = SensorFusionModule()
        self._onnx_session = self._load_onnx()
        self._state = _GestureState.IDLE
        self._last_motion_t = time.time()
        self._accumulate_start: Optional[float] = None
        self._cooldown_start: Optional[float] = None
        self._prev_vision: Optional[np.ndarray] = None
        self._motion_frame_count: int = 0
        self._last_window: Optional[np.ndarray] = None  # 마지막 분류에 쓰인 윈도우
        self._last_cam_window: Optional[np.ndarray] = None
        self._last_cam_ts: Optional[np.ndarray] = None

    # ─────────────────────── public API ─────────────────────────

    async def process_frame(self, frame) -> Optional[RecognitionResult]:
        fused = self._fusion.push_frame(frame)
        self.last_fused = fused   # 문장 인식기가 같은 프레임 피처를 쓴다
        return await self._run_state_machine(fused)

    def reset_session(self) -> None:
        self._fusion.reset()
        self._state = _GestureState.IDLE
        self._last_motion_t = time.time()
        self._accumulate_start = None
        self._prev_vision = None
        self._motion_frame_count = 0

    # ─────────────────────── state machine ──────────────────────

    async def _run_state_machine(self, ff: FusedFrame) -> Optional[RecognitionResult]:
        now = time.time()

        if self._state == _GestureState.COOLDOWN:
            if now - self._cooldown_start < self.COOLDOWN_S:
                return None
            self._fusion.reset()
            self._prev_vision = None
            self._motion_frame_count = 0
            self._state = _GestureState.IDLE

        motion_energy = self._compute_motion_energy(ff)
        threshold = (
            self.MOTION_THRESHOLD_GYRO
            if self._glove_present(ff)
            else self.MOTION_THRESHOLD_VISION
        )

        if motion_energy > threshold:
            self._motion_frame_count += 1
            self._last_motion_t = now  # 마지막 움직임 시각 갱신

        if self._state == _GestureState.IDLE:
            if motion_energy > threshold:
                self._fusion.reset()
                self._motion_frame_count = 1
                self._last_motion_t = now
                self._accumulate_start = now
                self._state = _GestureState.ACCUMULATING
            return None

        # ── ACCUMULATING ─────────────────────────────────────────
        # 60프레임(30fps × 2초)이 채워지면 분류. 조기 종료 없음.
        win_len = len(self._fusion._window)
        if win_len >= settings.WINDOW_SIZE:
            if self._motion_frame_count >= self.MIN_MOTION_FRAMES:
                logger.debug("classify(2s-window): frames=%d motion=%d",
                             win_len, self._motion_frame_count)
                return self._finalize(ff, now)
            # 움직임 부족 → 버리고 재시작
            self._fusion.reset()
            self._motion_frame_count = 0
            self._accumulate_start = None
            self._state = _GestureState.IDLE

        return None

    def _finalize(self, ff: FusedFrame, now: float) -> Optional[RecognitionResult]:
        self._last_window = self._fusion.get_window_array()  # 분류 전에 보존
        # 카메라 전용 단어 인식기(camera_words.py)용: 같은 창의 손 모양 + 손 위치, 프레임 시각
        self._last_cam_window, self._last_cam_ts = self._fusion.get_camera_window()
        result = self._infer(partial=False, ff=ff)
        self._state = _GestureState.COOLDOWN
        self._cooldown_start = now
        self._motion_frame_count = 0
        self._accumulate_start = None
        self._fusion.reset()
        return result

    # ─────────────────────── inference ──────────────────────────

    def _infer(self, partial: bool, ff: FusedFrame) -> Optional[RecognitionResult]:
        window = self._fusion.get_window_array()

        result: Optional[tuple] = None
        if window is not None and self._onnx_session is not None:
            result = self._onnx_infer(self._to_30fps(window))
        elif window is not None:
            # ONNX 모델이 없으면 카메라 손 모양 규칙으로 폴백
            # (flex는 카메라로 합성될 수 있어 글러브 규칙은 쓰지 않음)
            result = self._vision_infer(window)

        if result is None:
            return None

        label, confidence = result[0], result[1]
        candidates = result[2] if len(result) > 2 else [label]
        total = ff.vision_weight + ff.glove_weight + 1e-9
        return RecognitionResult(
            text=label,
            confidence=confidence,
            modality_weights=ModalityWeights(
                vision=round(ff.vision_weight / total, 3),
                glove=round(ff.glove_weight / total, 3),
            ),
            is_partial=partial,
            candidates=candidates,
        )

    def _vision_infer(self, window: np.ndarray) -> Optional[Tuple[str, float]]:
        """
        Gesture recognition from MediaPipe landmark geometry alone.

        Coordinate system (wrist-normalised, MediaPipe image space):
          y increases downward → extended finger has tip_y < pip_y

        Returns None when the gesture doesn't match a known sign.
        """
        # 손을 놓친 프레임(카메라 값이 전부 0)은 평균에서 제외
        def _hand_mean(vis: np.ndarray) -> Optional[np.ndarray]:
            vis = vis[np.abs(vis).sum(axis=1) > 0]
            if len(vis) < max(1, len(window) // 3):
                return None
            return vis.mean(axis=0).reshape(21, 3)

        # 오른손 데이터가 있으면 오른손 사용, 없으면 왼손으로 폴백
        lm = _hand_mean(window[:, :63])
        if lm is None:
            lm = _hand_mean(window[:, 63:126])
        if lm is None:
            return None

        extended = [lm[t, 1] < lm[p, 1] for t, p in zip(_TIPS, _PIPS)]
        thumb, index, middle, ring, pinky = extended

        # ── 좋아요 (thumbs up) ────────────────────────────────────
        if thumb and not index and not middle and not ring and not pinky:
            if lm[4, 1] < lm[2, 1] - 0.04:
                return "좋아요", 0.78

        # ── 브이 (V / peace sign) ─────────────────────────────────
        if index and middle and not ring and not pinky:
            return "브이", 0.76

        # ── 안녕하세요 (open hand) ────────────────────────────────
        if sum(extended[1:]) >= 3:
            return "안녕하세요", 0.72

        return None  # 인식되지 않은 손 모양 → 결과 없음

    def _glove_rule_infer(self, window: np.ndarray) -> Optional[Tuple[str, float]]:
        """Flex-sensor heuristic when glove is connected but ONNX absent."""
        flex = window[:, 126:131].mean(axis=0)   # 새 레이아웃: [126:131]=flex
        total_bend = float(flex.sum())

        if total_bend < 0.3:
            return "안녕하세요", 0.72
        if flex[0] < 0.2 and total_bend > 3.5:
            return "좋아요", 0.70
        if flex[1] < 0.2 and flex[2] < 0.2 and total_bend > 2.5:
            return "브이", 0.68
        return None

    def _to_30fps(self, window: np.ndarray) -> np.ndarray:
        """웹캠은 PC 마다 15~30fps 로 들어온다. 모델은 30fps 로 학습했으므로 프레임 시각으로 30fps 에 맞춰 다시 뽑는다
        (느린 PC 에서 같은 동작이 2배 빠른 동작처럼 보이던 문제)."""
        ts = np.array([f.timestamp for f in self._fusion._window], dtype=np.float64)
        if len(ts) != len(window) or len(ts) < 2 or ts[-1] - ts[0] <= 0:
            return window
        fps = (len(ts) - 1) / (ts[-1] - ts[0])
        if abs(fps - 30) < 3:
            return window
        pos = window[:, :window.shape[1] // 2]
        t30 = np.arange(ts[0], ts[-1], 1 / 30.0)
        idx = np.clip(np.searchsorted(ts, t30) , 1, len(ts) - 1)
        a, b = ts[idx - 1], ts[idx]
        w = ((t30 - a) / np.maximum(b - a, 1e-6))[:, None].astype(np.float32)
        res = pos[idx - 1] * (1 - w) + pos[idx] * w
        vel = np.zeros_like(res)
        vel[1:] = res[1:] - res[:-1]
        if len(res) > 60:   # 가운데 2초
            s = (len(res) - 60) // 2
            res, vel = res[s:s + 60], vel[s:s + 60]
            vel[0] = 0
        logger.debug("resampled %.1ffps -> 30fps (%d frames)", fps, len(res))
        return np.concatenate([res, vel], axis=1)

    def _onnx_infer(self, window: np.ndarray) -> Tuple[str, float]:
        # 모델 입력 차원을 ONNX 메타데이터에서 동적으로 읽어 처리
        expected_dim = self._onnx_session.get_inputs()[0].shape[2]  # (batch, T, D) → D
        seq = window[:, :expected_dim]
        if seq.shape[1] < expected_dim:
            pad = np.zeros((seq.shape[0], expected_dim - seq.shape[1]), dtype=np.float32)
            seq = np.concatenate([seq, pad], axis=1)
        if len(seq) < 60:
            # 학습(ml/training/dataset.py _pad_or_trim)과 같게 마지막 프레임 반복으로 패딩.
            # 0 패딩은 손 위치가 원점으로 튀어 속도 피처가 망가지고 인식이 거의 안 됨.
            pad = np.repeat(seq[-1:], 60 - len(seq), axis=0)
            half = expected_dim // 2
            if expected_dim % 2 == 0:
                pad[:, half:] = 0.0   # 멈춘 프레임의 속도 = 0
            seq = np.concatenate([seq, pad], axis=0)
        else:
            seq = seq[:60]
        inp = seq[np.newaxis].astype(np.float32)
        try:
            logits = self._onnx_session.run(None, {"input": inp})[0][0]
            probs = self._softmax(logits)
            self.last_probs = probs   # 연습 단어끼리 비교할 때 쓴다 (session.py)
            order = np.argsort(-probs)[:10]
            idx = int(order[0])
            cands = [SIGN_VOCAB.get(int(i), "?") for i in order]
            logger.info("word top5: %s", ", ".join(f"{SIGN_VOCAB.get(int(i), '?')} {probs[i]:.2f}" for i in order[:5]))
            return SIGN_VOCAB.get(idx, "?"), float(probs[idx]), cands
        except Exception as e:
            logger.warning("ONNX inference failed: %s", e)
            return None

    # ─────────────────────── utilities ──────────────────────────

    def _compute_motion_energy(self, ff: FusedFrame) -> float:
        """
        Returns a motion proxy scalar.
        - Glove present : uses glove_confidence flag (no raw gyro in current layout)
        - Vision only   : frame-to-frame velocity of landmark centroid
        """
        # Vision velocity: displacement of all landmarks between frames (양손 126D)
        vision = ff.fused_features[:126]
        if self._prev_vision is not None:
            delta = float(np.linalg.norm(vision - self._prev_vision))
            self._prev_vision = vision.copy()
            return delta
        self._prev_vision = vision.copy()
        return 0.0

    @staticmethod
    def _glove_present(ff: FusedFrame) -> bool:
        return ff.glove_confidence > 0.01

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()

    @staticmethod
    def _load_onnx():
        path = settings.ONNX_MODEL_PATH
        if not os.path.exists(path):
            logger.info(
                "ONNX model not found at '%s'. Using heuristic fallback.", path
            )
            return None
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 2
            opts.intra_op_num_threads = 2
            sess = ort.InferenceSession(path, sess_options=opts)
            logger.info("ONNX model loaded from '%s'", path)
            return sess
        except Exception as e:
            logger.error("Failed to load ONNX model: %s", e)
            return None
