"""
수업 결과 리포트 — 오답노트 · 내 동작 리플레이 · 텍스트 피드백
================================================================

수업 중 판정한 시도마다 (목표, 인식된 것, 맞았는지, 그 순간 2초 동안의 내 손 좌표)를 모아 두었다가
수업이 끝나면 한 번에 정리해 보낸다. 화면(studio.js)은 틀린 단어부터 보여 주고, 내 손 동작을 다시 그려 주며,
'선생님 동작 보기'로 아바타가 바른 동작을 다시 한다.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from app.services.avatar import expression
from app.services.tutor import curriculum as cur

REPLAY_S = 2.2      # 판정 직전 이만큼의 손 동작을 리플레이로 남긴다
REPLAY_STEP = 2     # 프레임 2개 중 1개만 (30fps → 15fps)


def _pts(vision) -> Optional[List[List[float]]]:
    if vision is None or not vision.landmarks:
        return None
    return [[round(p.x, 3), round(p.y, 3)] for p in vision.landmarks]


class SessionRecorder:
    def __init__(self) -> None:
        self._frames: Deque[Tuple[float, Optional[list], Optional[list]]] = deque(maxlen=120)
        self.attempts: List[dict] = []
        self.started = time.time()

    def push_frame(self, ts: float, right, left) -> None:
        self._frames.append((ts, _pts(right), _pts(left)))

    def add_attempt(self, target: str, got: str, correct: bool, kind: str = "word") -> None:
        if not self._frames:
            return
        end = self._frames[-1][0]
        clip = [f for f in self._frames if end - f[0] <= REPLAY_S][::REPLAY_STEP]
        self.attempts.append({
            "kind": kind, "target": target, "got": got, "correct": bool(correct), "t": round(time.time() - self.started, 1),
            "replay": {"fps": 30 / REPLAY_STEP, "frames": [[r, l] for _, r, l in clip]},
        })

    def build(self, mode: str, title: str) -> dict:
        by_target: Dict[str, List[dict]] = {}
        for a in self.attempts:
            by_target.setdefault(a["target"], []).append(a)
        items = []
        for target, tries in by_target.items():
            wrong = [a for a in tries if not a["correct"]]
            ok = any(a["correct"] for a in tries)
            gloss = target.split() if " " in target else [target]
            desc = cur.KSL_DESCRIPTIONS.get(target, "") if len(gloss) == 1 else ""
            face = expression.face_note(gloss, target)[1] or ""
            confused = sorted({a["got"] for a in wrong if a["got"] and a["got"] != target})
            tip = _tip(target, ok, len(tries), confused, desc, face)
            # 리플레이: 틀린 시도 중 마지막 (없으면 맞힌 시도)
            shown = (wrong or tries)[-1]
            items.append({"target": target, "gloss": gloss, "attempts": len(tries), "wrong": len(wrong), "passed": ok,
                          "confused": confused, "tip": tip, "description": desc, "replay": shown["replay"]})
        items.sort(key=lambda i: (i["passed"], -i["wrong"]))
        total = len(self.attempts)
        correct = sum(a["correct"] for a in self.attempts)
        return {"type": "session_report", "mode": mode, "title": title, "attempts": total, "correct": correct,
                "minutes": round((time.time() - self.started) / 60, 1),
                "feedback": _overall(items, total, correct), "items": items}


def _tip(target: str, ok: bool, n: int, confused: List[str], desc: str, face: str) -> str:
    parts = []
    if ok and n == 1:
        parts.append("한 번에 정확히 했어요.")
    elif ok:
        parts.append(f"{n}번 만에 성공했어요.")
    else:
        parts.append(f"{n}번 시도했지만 아직 통과하지 못했어요.")
    if confused:
        parts.append(f"'{'·'.join(confused[:3])}'(으)로 보인 적이 있어요. 손 모양과 위치를 다시 확인해 보세요.")
    if desc:
        parts.append(f"바른 동작: {desc}")
    if face:
        parts.append(f"표정: {face}")
    return " ".join(parts)


def _overall(items: List[dict], total: int, correct: int) -> str:
    if not total:
        return "이번 수업에서는 판정한 수어가 없었어요. 손 전체가 화면에 들어오게 앉아 다시 해 보세요."
    good = [i["target"] for i in items if i["passed"] and i["wrong"] == 0]
    retry = [i["target"] for i in items if not i["passed"] or i["wrong"] >= 2]
    s = f"{total}번 중 {correct}번 정답 ({round(correct / total * 100)}%)."
    if good:
        s += f" 잘한 것: {', '.join(good[:5])}."
    if retry:
        s += f" 다시 볼 것: {', '.join(retry[:5])} — 아래 오답노트에서 내 동작과 선생님 동작을 비교해 보세요."
    else:
        s += " 모두 잘했어요!"
    return s
