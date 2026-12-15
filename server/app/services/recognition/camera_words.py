"""
카메라 전용 단어 인식기 — AI Hub 정면 영상을 앱과 같은 MediaPipe Hands 로 다시 뽑은 좌표로 학습한 모델
=====================================================================================================
기존 단어 모델(engine.py)은 AI Hub OpenPose 3D 좌표로 학습해, 웹캠(MediaPipe) 좌표와 모양이 달라 수업 단어끼리도 자주 헷갈렸다.
이 모델은 학습 좌표를 웹캠과 같은 추적기로 만들고, 손 모양(136)에 손이 화면 어디 있는지(손목 위치·손 크기, 8)를 더했다.
학습: ml/training/train_camera_words.py. 파일은 AI Hub 파생이라 저장소에 두지 않는다
(server/ml/models/camera_words.onnx, camera_words.json).

입력: fusion.get_camera_window() 의 (T, 144) 와 프레임 시각 — 엔진이 분류한 같은 2초 창.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional, Sequence

import numpy as np

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()
MODEL_DIR = os.path.dirname(settings.ONNX_MODEL_PATH)


class CameraWordRecognizer:
    def __init__(self, model_dir: str = MODEL_DIR) -> None:
        self.session = None
        self.words: list = []
        onnx_path = os.path.join(model_dir, "camera_words.onnx")
        meta_path = os.path.join(model_dir, "camera_words.json")
        if not (os.path.exists(onnx_path) and os.path.exists(meta_path)):
            logger.info("카메라 단어 인식기 없음 (%s)", onnx_path)
            return
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            meta = json.load(open(meta_path, encoding="utf-8"))
            self.words = meta["words"]
            self.mu = np.asarray(meta["mu"], np.float32)
            self.sd = np.asarray(meta["sd"], np.float32)
            self.win = int(meta.get("win", 60))
            self.margin = float(meta.get("deck_margin", 1.0))
            self.index = {w: i for i, w in enumerate(self.words)}
            logger.info("카메라 단어 인식기: %d 단어", len(self.words))
        except Exception as e:  # noqa: BLE001
            logger.warning("카메라 단어 인식기를 못 읽음 (%s)", e)
            self.session = None

    @property
    def available(self) -> bool:
        return self.session is not None

    def covers(self, words: Sequence[str]) -> bool:
        return self.available and len(words) >= 2 and all(w in self.index for w in words)

    def _prepare(self, window: np.ndarray, ts: Optional[np.ndarray]) -> np.ndarray:
        x = np.asarray(window, np.float32)
        # 웹캠이 30fps 가 아니면 프레임 시각으로 30fps 에 맞춘다 (engine._to_30fps 와 같은 이유)
        if ts is not None and len(ts) == len(x) and len(ts) > 1 and ts[-1] > ts[0]:
            fps = (len(ts) - 1) / (ts[-1] - ts[0])
            if abs(fps - 30) >= 3:
                t30 = np.arange(ts[0], ts[-1], 1 / 30.0)
                idx = np.clip(np.searchsorted(ts, t30), 1, len(ts) - 1)
                a, b = ts[idx - 1], ts[idx]
                w = ((t30 - a) / np.maximum(b - a, 1e-6))[:, None].astype(np.float32)
                x = x[idx - 1] * (1 - w) + x[idx] * w
        x = x[:self.win]
        if len(x) < self.win:
            x = np.concatenate([x, np.repeat(x[-1:], self.win - len(x), 0)])
        v = np.zeros_like(x)
        v[1:] = x[1:] - x[:-1]
        return ((np.concatenate([x, v], 1) - self.mu) / self.sd)[None].astype(np.float32)

    def probs(self, window: np.ndarray, ts: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if not self.available or window is None or len(window) < 5:
            return None
        logits = self.session.run(None, {"input": self._prepare(window, ts)})[0][0]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def rank(self, window: np.ndarray, ts: Optional[np.ndarray], candidates: Sequence[str]) -> Optional[Dict[str, float]]:
        """후보 단어들 안에서 다시 정규화한 확률 (높은 순)"""
        p = self.probs(window, ts)
        if p is None:
            return None
        c = [w for w in candidates if w in self.index]
        if len(c) < 2:
            return None
        s = np.array([p[self.index[w]] for w in c], np.float64)
        s = s / max(s.sum(), 1e-12)
        return dict(sorted(zip(c, s.tolist()), key=lambda kv: -kv[1]))
