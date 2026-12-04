"""
몸 통과 막기: 아바타 손·아래팔이 몸통이나 얼굴 속으로 들어가지 않게 손목을 몸 밖으로 밀고 팔을 다시 푼다.

리타깃은 팔 마디의 '방향'만 옮기는데, 메타휴먼은 AI Hub 수어자보다 가슴이 두껍고 어깨가 좁아서
수어자가 가슴 바로 앞에 둔 손이 아바타에서는 가슴 속에 묻히거나 반대편 몸통을 뚫고 지나간다.

몸 모양은 웹 아바타 메시(셔츠 몸통 + 얼굴·목)에서 뽑은 높이맵 client/assets/avatar/body_grid.json 을 쓴다
(가로 x, 높이 z 1 cm 칸마다 몸 겉면의 앞(front)·뒤(back) 깊이, 컴포넌트 좌표 cm).
손 점(손목·손가락 21점)과 아래팔 중간이 그 안에 있으면, 앞으로 빼는 거리와 옆으로 빼는 거리 중 짧은 쪽으로 손을 통째로 옮긴다.
프레임마다 따로 밀면 떨리므로, 미는 양을 시간으로 부드럽게 한 뒤 두 관절 IK 로 팔꿈치를 다시 구한다.
손 모양은 바뀌지 않는다 (손가락 점은 손목과 함께 평행 이동).
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Sequence

import numpy as np

from app.services.avatar.arm_ik import ArmIK, _unit

MARGIN = 0.3          # 몸 겉면(이미 1.5 cm 두께를 더해 둠) 밖으로 더 띄우는 거리 cm (손가락 굵기는 그 1.5 cm 로 충분)
ARM_MARGIN = 2.0      # 아래팔은 굵으니 더 띄운다 (겉면 두께 1.5 cm 에 더해)
ITERS = 4
SMOOTH = 3            # 미는 양 시간 평활 반경 (프레임)


class BodyGrid:
    def __init__(self, path: str) -> None:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        self.x0, self.z0, self.step = float(d["x0"]), float(d["z0"]), float(d["step"])
        nan = float("nan")
        self.front = np.array([[nan if v is None else v for v in r] for r in d["front"]], dtype=np.float64)
        self.back = np.array([[nan if v is None else v for v in r] for r in d["back"]], dtype=np.float64)
        self.nz, self.nx = self.front.shape

    def push(self, p: np.ndarray, margin: float) -> np.ndarray:
        """점 p(cm, 컴포넌트)가 몸 안이면 밖으로 나가는 가장 짧은 이동 (앞 또는 옆). 밖이면 0."""
        i = int(round((p[0] - self.x0) / self.step))
        k = int(round((p[2] - self.z0) / self.step))
        if not (0 <= i < self.nx and 0 <= k < self.nz):
            return np.zeros(3)
        f, b = self.front[k, i], self.back[k, i]
        if np.isnan(f) or not (b < p[1] < f + margin):
            return np.zeros(3)
        fwd = f + margin - p[1]
        # 옆: 같은 높이에서 이 깊이(y)가 몸 밖이 되는 가장 가까운 칸
        row_f, row_b = self.front[k], self.back[k]
        outside = np.isnan(row_f) | (row_f + margin < p[1]) | (row_b > p[1])
        best = None
        for sgn in (-1, 1):
            j = i
            while 0 <= j < self.nx and not outside[j]:
                j += sgn
            dx = (j - i) * self.step + sgn * margin
            if best is None or abs(dx) < abs(best):
                best = dx
        if best is not None and abs(best) < fwd:
            return np.array([best, 0.0, 0.0])
        return np.array([0.0, fwd, 0.0])


_GRID: Dict[str, Optional[BodyGrid]] = {}


def load(path: str) -> Optional[BodyGrid]:
    if path not in _GRID:
        _GRID[path] = BodyGrid(path) if os.path.exists(path) else None
    return _GRID[path]


def _arm(ik: ArmIK, kp, J, s, h):
    sh = ik.side[s][0]
    sh_s, el_s, wr_s = kp[J[f"{s}_shoulder"]], kp[J[f"{s}_elbow"]], kp[J[f"{s}_wrist"]]
    E = sh + _unit(ik.to_comp(el_s - sh_s)) * ik.side[s][1]
    W = E + _unit(ik.to_comp(wr_s - el_s)) * ik.side[s][2]
    pts = np.array([kp[J[f"{h}_{i}"]] for i in range(21)])
    have = np.abs(pts).sum(1) > 0
    hs = np.linalg.norm(pts[9] - pts[0]) if have[0] and have[9] else 0.0
    kh = ik.hand_len[s] / hs if hs > 1e-6 else 0.0
    H = W + (np.array([ik.to_comp(p - wr_s) for p in pts[have]]) * kh if kh else np.zeros((0, 3)))
    return E, W, H


def _need(grid: BodyGrid, E, W, H) -> np.ndarray:
    """손 전체를 몸 밖으로 빼려면 손목을 얼마나 옮겨야 하나 (가장 깊이 박힌 점 기준)."""
    best = np.zeros(3)
    for p in list(H) + [W]:
        v = grid.push(p, MARGIN)
        if v @ v > best @ best:
            best = v
    for f in (0.55, 0.8):    # 아래팔: 손목을 옮기면 그 지점은 대략 f 만큼 따라온다
        v = grid.push(E + (W - E) * f, ARM_MARGIN) / f
        if v @ v > best @ best:
            best = v
    return best


def apply(kp: np.ndarray, joints: Sequence[str], ik: ArmIK, grid: Optional[BodyGrid]) -> np.ndarray:
    if grid is None:
        return kp
    J = {n: i for i, n in enumerate(joints)}
    out = kp.astype(np.float64).copy()
    n = len(out)
    for s, h in (("r", "rh"), ("l", "lh")):
        # 1) 프레임마다 손목을 밀 양 (밀고 IK 로 다시 확인을 몇 번 반복)
        D = np.zeros((n, 3))
        for t in range(n):
            E0, W0, H0 = _arm(ik, out[t], J, s, h)
            d = np.zeros(3)
            for _ in range(ITERS):
                E, Wt = ik.two_bone(s, W0 + d, E0)
                v = _need(grid, E, Wt, H0 - W0 + Wt)
                if v @ v < 0.04:
                    break
                d = d + v
            D[t] = d
        if not np.abs(D).any():
            continue
        # 2) 시간 평활 (잠깐만 미는 프레임이 튀지 않게). 원래보다 덜 밀게 되면 원래 값을 쓴다
        S = np.copy(D)
        for t in range(n):
            a, b = max(0, t - SMOOTH), min(n, t + SMOOTH + 1)
            w = 1.0 - np.abs(np.arange(a, b) - t) / (SMOOTH + 1)
            S[t] = (D[a:b] * w[:, None]).sum(0) / w.sum()
            if np.linalg.norm(S[t]) < np.linalg.norm(D[t]):
                S[t] = D[t]
        # 3) 팔 다시 풀기, 수어자 좌표로 방향만 되돌린다
        for t in range(n):
            if not S[t].any():
                continue
            kp_t = out[t]
            sh = ik.side[s][0]
            sh_s, el_s, wr_s = kp_t[J[f"{s}_shoulder"]], kp_t[J[f"{s}_elbow"]], kp_t[J[f"{s}_wrist"]]
            E0, W0, _ = _arm(ik, kp_t, J, s, h)
            E, T = ik.two_bone(s, W0 + S[t], E0)
            new_el = sh_s + ik.to_signer(_unit(E - sh)) * np.linalg.norm(el_s - sh_s)
            new_wr = new_el + ik.to_signer(_unit(T - E)) * np.linalg.norm(wr_s - el_s)
            delta = new_wr - wr_s
            kp_t[J[f"{s}_elbow"]] = new_el
            kp_t[J[f"{s}_wrist"]] = new_wr
            for i in range(21):
                j = J[f"{h}_{i}"]
                if np.abs(kp_t[j]).sum() > 0:
                    kp_t[j] = kp_t[j] + delta
    return out.astype(np.float32)


def report(kp: np.ndarray, joints: Sequence[str], ik: ArmIK, grid: BodyGrid) -> dict:
    """검사용: 프레임별로 몸 안에 들어간 가장 깊은 거리 (cm) — 손, 아래팔."""
    J = {n: i for i, n in enumerate(joints)}
    res = {"hand": [], "arm": []}
    for t in range(len(kp)):
        mh = ma = 0.0
        for s, h in (("r", "rh"), ("l", "lh")):
            E, W, H = _arm(ik, kp[t].astype(np.float64), J, s, h)
            for p in list(H) + [W]:
                mh = max(mh, float(np.linalg.norm(grid.push(p, 0.0))))
            for f in (0.55, 0.8):
                ma = max(ma, float(np.linalg.norm(grid.push(E + (W - E) * f, 1.5))))
        res["hand"].append(mh)
        res["arm"].append(ma)
    return res
