"""
상황 문장 판정 — 여러 수어자의 예시 동작과 비교 (가까운 예시 찾기)
================================================================
상황 문장 모드에서는 지금 해야 할 문장을 안다. 사용자의 한 문장(손을 올렸다 내릴 때까지)을 이 상황 문장들의
예시(AI Hub 정면 영상을 앱과 같은 MediaPipe 로 다시 뽑은 것, ml/tools/sentence_templates.py)와 비교해
가장 가까운 문장을 고른다. 예시 파일은 AI Hub 파생이라 저장소에 두지 않는다 (server/ml/models/sentence_templates.npz).

프레임 피처: fusion 의 손 모양 136 + 손 위치 8 (= camera_words 와 같음).
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()
MODEL_DIR = os.path.dirname(settings.ONNX_MODEL_PATH)

N_RESAMPLE = 16
K = 5


def segment_active(x: np.ndarray, min_frames: int = 10) -> Optional[np.ndarray]:
    """손이 하나라도 보이는 프레임만 (손 위치 피처의 '보임' 칸 기준)"""
    x = np.asarray(x, np.float32)
    vis = (x[:, 139] > 0) | (x[:, 143] > 0) if x.shape[1] >= 144 else np.abs(x[:, :126]).sum(1) > 0
    idx = np.nonzero(vis)[0]
    if len(idx) < min_frames:
        return None
    return x[idx]          # 두 손 다 안 보이는 프레임(화면 밖으로 내림·끊김)은 뺀다


def embed(x: np.ndarray) -> np.ndarray:
    idx = np.linspace(0, len(x) - 1, N_RESAMPLE).round().astype(int)
    return np.concatenate([x[idx].ravel(), x.mean(0), x.std(0)]).astype(np.float32)


class SentenceMatcher:
    def __init__(self, path: Optional[str] = None) -> None:
        path = path or os.path.join(MODEL_DIR, "sentence_templates.npz")
        self.glosses: List[str] = []
        self.min_share = 0.5
        self.max_dist = float("inf")   # 이보다 멀면 (예시 어느 것과도 닮지 않음) 판정하지 않는다
        self.last_dist = float("inf")
        if not os.path.exists(path):
            logger.info("상황 문장 예시 없음 (%s)", path)
            return
        d = np.load(path)
        off = np.concatenate([[0], np.cumsum(d["lens"])])
        X = d["X"]
        self.seqs = [X[off[i]:off[i + 1]] for i in range(len(d["lens"]))]
        self.glosses = [str(g) for g in d["glosses"]]
        self.signers = [str(s) for s in d["signers"]]
        self.E = np.stack([embed(s) for s in self.seqs])
        self.mu, self.sd = self.E.mean(0), np.maximum(self.E.std(0), 0.05)   # 예시에서 거의 안 변하는 값(손 보임 등)이 튀지 않게
        self.Z = (self.E - self.mu) / self.sd
        if "max_dist" in d.files:
            self.max_dist = float(d["max_dist"])
        logger.info("상황 문장 예시: %d개 (%d문장), 거리 한도 %.1f", len(self.glosses), len(set(self.glosses)), self.max_dist)

    @property
    def available(self) -> bool:
        return bool(self.glosses)

    def covers(self, cands: Sequence[str]) -> bool:
        have = set(self.glosses)
        return self.available and len(cands) >= 2 and all(c in have for c in cands)

    def match(self, seq: np.ndarray, cands: Sequence[str], exclude_signer: Optional[str] = None
              ) -> Tuple[Optional[str], float]:
        """cands(글로스 문자열 '지하철 곳 9호') 중 가장 가까운 문장과 표 비율. seq: (T, 144) 한 문장 구간"""
        if not self.available or seq is None or len(seq) < 10:
            return None, 0.0
        mask = np.array([g in cands and s != exclude_signer for g, s in zip(self.glosses, self.signers)])
        if mask.sum() < 2:
            return None, 0.0
        z = (embed(np.asarray(seq, np.float32)) - self.mu) / self.sd
        d = np.linalg.norm(self.Z[mask] - z, axis=1)
        self.last_dist = float(d.min())
        g = [x for x, m in zip(self.glosses, mask) if m]
        votes: Dict[str, float] = {}
        for j in np.argsort(d)[:K]:
            votes[g[j]] = votes.get(g[j], 0.0) + 1.0 / (d[j] + 1e-6)
        best = max(votes, key=votes.get)
        return best, votes[best] / sum(votes.values())

    def accepts(self, seq: np.ndarray, target: str, cands: Sequence[str], exclude_signer: Optional[str] = None
                ) -> Tuple[bool, str]:
        best, share = self.match(seq, cands, exclude_signer)
        if best is None:
            return False, "예시 없음"
        if self.last_dist > self.max_dist:
            return False, f"예시와 거리 {self.last_dist:.1f} > {self.max_dist:.1f}"
        if best != target or share < self.min_share:
            return False, f"가장 가까운 문장 '{best}' ({share:.0%})"
        return True, f"예시 중 '{best}' 와 가장 가까움 ({share:.0%}, 거리 {self.last_dist:.1f})"
