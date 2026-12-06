"""
사용자 맞춤 인식기 (가까운 예시 찾기)
=====================================

AI Hub 로 학습한 단어 모델은 웹캠 손 좌표와 학습 좌표(OpenPose 3D)가 달라, 같은 사람이라도 비슷한 단어를 자주 헷갈린다.
사용자가 '데이터 수집' 화면에서 단어마다 몇 번 녹화해 두면(ml/data/<단어>/*.npy), 이번 동작과 가장 가까운 녹화를 찾아
그 단어로 본다. 연습 단어처럼 후보가 몇 개뿐일 때 특히 잘 맞는다
(성현 님 '내 손 등록' 녹화 46회로 하나씩 빼고 시험: 91%. 모델만 쓸 때 수업 단어 중 1등 70%).
"""

from __future__ import annotations

import glob
import logging
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join("ml", "data")
MIN_PER_WORD = 3      # 단어마다 이만큼은 녹화가 있어야 그 단어를 맞춤 인식에 쓴다
# 가장 가까운 녹화 1개로 판정. '내 손 등록' 녹화 46개 leave-one-out: k=1 91%, k=3 85%, k=5 78%
K = 1


def embed(window: np.ndarray) -> np.ndarray:
    """(T, 136 또는 272) → 고정 길이 벡터: 손이 보이는 프레임을 12칸으로 다시 뽑은 것 + 평균 + 표준편차"""
    w = np.asarray(window, dtype=np.float32)[:, :136]
    vis = np.abs(w[:, :126]).sum(1) > 0
    if vis.sum() >= 5:
        w = w[vis]
    idx = np.linspace(0, len(w) - 1, 12).round().astype(int)
    return np.concatenate([w[idx].ravel(), w.mean(0), w.std(0)])


class PersonalRecognizer:
    def __init__(self, data_dir: str = DATA_DIR) -> None:
        self.data_dir = data_dir
        self._sig: Optional[Tuple] = None
        self._X = np.zeros((0, 1), np.float32)
        self._y: List[str] = []

    def _files(self) -> List[str]:
        return sorted(glob.glob(os.path.join(self.data_dir, "*", "*.npy")))

    def _reload_if_changed(self) -> None:
        files = self._files()
        sig = (len(files), max((os.path.getmtime(f) for f in files), default=0))
        if sig == self._sig:
            return
        self._sig = sig
        # '내 손 등록'으로 녹화한 것(sample_*)을 쓰고, 그게 모자란 단어만 연습 기록(practice_*)까지 쓴다
        clean: Dict[str, int] = {}
        for f in files:
            if os.path.basename(f).startswith("sample_"):
                w = os.path.basename(os.path.dirname(f))
                clean[w] = clean.get(w, 0) + 1
        files = [f for f in files if os.path.basename(f).startswith("sample_")
                 or clean.get(os.path.basename(os.path.dirname(f)), 0) < MIN_PER_WORD]
        X, y = [], []
        for f in files:
            try:
                X.append(embed(np.load(f)))
                y.append(os.path.basename(os.path.dirname(f)))
            except (OSError, ValueError):
                continue
        self._X = np.array(X, np.float32) if X else np.zeros((0, 1), np.float32)
        self._y = y
        if y:
            logger.info("맞춤 인식기: 녹화 %d개 (%s)", len(y), ", ".join(f"{w} {y.count(w)}" for w in sorted(set(y))))

    def counts(self) -> Dict[str, int]:
        self._reload_if_changed()
        return {w: self._y.count(w) for w in set(self._y)}

    def predict(self, window: np.ndarray, candidates: Sequence[str]) -> Optional[Tuple[str, float]]:
        """candidates 중 녹화가 충분한 단어들 안에서 가장 가까운 단어와 투표 비율(0~1). 쓸 수 없으면 None"""
        self._reload_if_changed()
        if window is None or not self._y:
            return None
        cnt = {w: self._y.count(w) for w in candidates}
        usable = [w for w, n in cnt.items() if n >= MIN_PER_WORD]
        if len(usable) < 2:
            return None
        mask = np.array([lbl in usable for lbl in self._y])
        X = self._X[mask]
        y = [lbl for lbl, m in zip(self._y, mask) if m]
        mu, sd = X.mean(0), X.std(0) + 1e-6
        z = (embed(window) - mu) / sd
        d = np.linalg.norm((X - mu) / sd - z, axis=1)
        votes: Dict[str, float] = {}
        for j in np.argsort(d)[:K]:
            votes[y[j]] = votes.get(y[j], 0.0) + 1.0 / (d[j] + 1e-6)
        best = max(votes, key=votes.get)
        return best, votes[best] / sum(votes.values())
