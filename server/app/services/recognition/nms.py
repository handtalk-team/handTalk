"""
비수지 신호(표정·머리 움직임) 모으기
=====================================

웹캠 얼굴에서 프레임마다 들어오는 값(FaceData)을 몇 초 동안 모아 두었다가,
한 문장을 다 했을 때 그 문장에 어떤 비수지 신호가 있었는지 하나로 정한다.

    neg  고개 젓기          → 부정 문장
    wh   눈썹 찡그림        → 의문사 질문 (누구·무엇·어디·언제·왜·어떻게)
    yn   눈썹 올림          → 예/아니오 질문

아바타 쪽 규칙(services/avatar/motion_synth.non_manual)과 같은 이름을 쓴다.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Optional

LABELS = {"neg": "고개 젓기 (부정)", "wh": "눈썹 찡그림 (의문사 질문)", "yn": "눈썹 올림 (예/아니오 질문)"}
SPOKEN = {"neg": "부정", "wh": "의문사 질문", "yn": "예/아니오 질문"}


class NmsTracker:
    MIN_SHARE = 0.2      # 문장 동안 이 비율 이상 그 표정이면 있었다고 본다

    def __init__(self, keep_s: float = 8.0) -> None:
        self.keep_s = keep_s
        self._hist: deque = deque()

    def push(self, face, ts: Optional[float] = None) -> None:
        now = ts if ts is not None else time.time()
        self._hist.append((now, face))
        while self._hist and now - self._hist[0][0] > self.keep_s:
            self._hist.popleft()

    def summarize(self, seconds: float = 5.0, now: Optional[float] = None) -> Optional[str]:
        now = now if now is not None else time.time()
        faces = [f for t, f in self._hist if now - t <= seconds]
        if len(faces) < 5:
            return None
        n = len(faces)
        if sum(f.shake for f in faces) >= 2:
            return "neg"
        furrow = sum(f.furrowed for f in faces) / n
        raise_ = sum(f.raised for f in faces) / n
        if furrow >= self.MIN_SHARE and furrow >= raise_:
            return "wh"
        if raise_ >= self.MIN_SHARE:
            return "yn"
        return None

    def clear(self) -> None:
        self._hist.clear()
