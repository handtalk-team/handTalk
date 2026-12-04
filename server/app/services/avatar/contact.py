"""
닿는 자리와 반복: 사전·AI Hub 영상에서 손이 몸에 '닿고', 짧게 '두 번 톡톡' 치는 단어를 아바타도 그렇게 하게 한다.

동작 생성 모델은 여러 수어자를 평균 내며 배워서, 손을 목표 자리 근처에 '머물게'는 하지만
짧게 닿았다 떨어지는 반복(톡톡)은 뭉개지고, 수어자마다 닿는 자리가 조금씩 다르면 살짝 떨어진 채로 멈춘다.
(예: '좋다'는 AI Hub 문장 36개에서 주먹이 코에 닿는데(거리 0.07) 모델은 얼굴 옆 0.5 거리에 머묾,
'감사'·'싫다'·'괜찮다'는 영상에서는 2~3번 톡톡 치는데 모델은 그 자리에 가만히 있음.)

여기서는 손이 목표에 가장 가까이 머무는 구간을 찾아, 그 구간 동안 오른손(손목과 손가락 전체)을 평행 이동해
목표에 닿게 하고, 정해진 횟수만큼 살짝 떼었다 다시 닿게 한다. 손 모양과 팔 방향은 그대로다
(팔은 이후 arm_ik 가 손목 위치에 맞춰 다시 푼다).

좌표: 수어자 공간 (X 오른쪽, Y 앞, Z 위, 목 원점, 어깨너비 1).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

# 단어 → (목표, 닿는 횟수). 근거: 국립국어원 한국수어사전 설명 + AI Hub 영상(문장·단어) 실측
CONTACT: Dict[str, Tuple[str, int]] = {
    "감사": ("lh_back", 2),    # 세운 오른손 새끼손가락 쪽으로 왼 손등을 톡톡
    "괜찮다": ("chin", 2),      # 새끼손가락 끝으로 턱을 톡톡
    "좋다": ("nose", 1),        # 주먹을 코에 댄다
    "싫다": ("chest", 2),       # 엄지·검지 끝으로 가슴을 톡톡
}

GAP = 0.035      # 닿았을 때 남기는 틈 (손가락 두께, 어깨너비 단위)
LIFT = 0.12      # 톡톡 칠 때 떼는 높이
WINDOW = 0.22    # 가장 가까운 거리보다 이만큼 안쪽인 프레임을 '머무는 구간'으로 본다


def _target(kp: np.ndarray, J: Dict[str, int], name: str) -> np.ndarray:
    nose, neck = kp[:, J["nose"]], kp[:, J["neck"]]
    if name == "nose":
        return nose + np.array([0.0, 0.08, 0.0])                # 코끝 (얼굴 앞쪽)
    if name == "chin":
        return nose + (neck - nose) * 0.33 + np.array([0.0, 0.06, 0.0])   # 턱끝
    if name == "chest":
        return neck + np.array([0.0, 0.12, -0.32])              # 가슴 가운데 앞
    if name == "lh_back":
        L = np.stack([kp[:, J[f"lh_{i}"]] for i in (0, 5, 9, 13, 17)], 1)
        c = L.mean(1)
        n = np.cross(L[:, 1] - L[:, 0], L[:, 4] - L[:, 0])     # 왼손 손바닥 법선
        n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
        n = np.where((n[:, 2:3] < 0), -n, n)                    # 손등 쪽(위)
        return c + n * 0.03
    raise KeyError(name)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def apply(kp: np.ndarray, joints: Sequence[str], gloss: Sequence[str],
          spans: Optional[Sequence[Tuple[int, int]]] = None) -> np.ndarray:
    J = {n: i for i, n in enumerate(joints)}
    out = kp.astype(np.float64).copy()
    if len(gloss) == 1:
        spans = [(0, len(out))]
    elif spans is None or len(spans) != len(gloss):
        return kp
    rh = [J[f"rh_{i}"] for i in range(21)] + [J["r_wrist"]]
    tips = [J[f"rh_{i}"] for i in (4, 8, 12, 16, 20)]
    for g, (s0, s1) in zip(gloss, spans):
        rule = CONTACT.get(g)
        if not rule or s1 - s0 < 6:
            continue
        name, reps = rule
        T = _target(out, J, name)
        seg = slice(s0, s1)
        d = np.linalg.norm(out[seg][:, tips] - T[seg][:, None], axis=2)      # (n, 5)
        f = int(np.argmin(d.min(0)))                                         # 가장 가까이 가는 손가락
        df = d[:, f]
        near = np.where(df < df.min() + WINDOW)[0]
        if len(near) < 3:
            continue
        a, b = s0 + near[0], s0 + near[-1] + 1
        n = b - a
        u = (np.arange(n) + 0.5) / n
        # 구간 가장자리 부드럽게 들어가고 나오기
        edge = _smoothstep(np.minimum(u, 1 - u) / 0.2)
        # 반복: reps 번 닿기 (닿는 순간 틈 GAP, 사이사이 LIFT 만큼 뗌)
        if reps > 1:
            lift = LIFT * (1 + np.cos(2 * np.pi * reps * u)) / 2     # u = (k+0.5)/reps 에서 닿음
        else:
            lift = np.zeros(n)
        for k, t in enumerate(range(a, b)):
            tip = out[t, tips[f]]
            v = T[t] - tip
            dist = np.linalg.norm(v)
            if dist < 1e-6:
                continue
            want = GAP + lift[k]
            move = v / dist * (dist - want) * edge[k]
            out[t, rh] += move
        # 팔꿈치도 손목을 반쯤 따라가게 (팔이 꺾여 보이지 않게)
        if "r_elbow" in J:
            w0 = out[a:b, J["r_wrist"]] - kp[a:b, J["r_wrist"]]
            out[a:b, J["r_elbow"]] += 0.5 * w0
    return out.astype(np.float32)
