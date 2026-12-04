"""
수어 표정 (비수지 신호): 아바타가 지을 표정과 튜터가 설명할 표정 안내.

한국수어에서 표정은 문법이자 뜻의 일부다.
  - 문법 표정: 예/아니오 질문(yn), 의문사 질문(wh), 부정(neg). 문장 뒷부분에 얹는다.
  - 감정 표정: '슬프다'를 웃으며 하면 뜻이 흐려진다. 감정 단어는 그 단어 동안 같은 감정의 얼굴을 한다.
국립국어원 한국수어사전 상세 화면에는 표정 항목이 따로 없어서, 단어별 표정은 단어 뜻(감정)과
한국수어 문법의 일반적인 비수지 신호(질문 때 눈썹, 부정 때 고개 젓기)를 따른다.
입 모양(구형)은 다루지 않는다.

아바타(client/src/components/face-rig.js EXPRESSIONS)와 같은 표정 이름을 쓴다.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

WH_WORDS = {"무엇", "어디", "언제", "누구", "왜", "어떻게", "몇", "얼마", "방법", "곳", "몇호", "몇분", "몇사람", "몇+사람"}
NEG_WORDS = {"없다", "아니다", "안되다", "못하다", "불가능", "싫다", "모르다", "안"}

# 단어 → 감정 표정 (끝의 숫자·따옴표는 떼고 찾는다: 싫다1 → 싫다)
EMOTION = {
    "happy": ["감사", "감사하다", "감사합니다", "반갑다", "좋다", "즐겁다", "행복", "행복하다", "웃다", "축하",
              "만족", "감동", "사랑", "재미있다"],
    "sad": ["슬프다", "우울", "섭섭하다", "그립다", "실망", "안타깝다", "불쌍", "후회", "외롭다"],
    "sorry": ["죄송", "죄송하다", "미안합니다", "미안하다"],
    "angry": ["화나다", "화가", "짜증", "짜증내다", "밉다", "못마땅하다"],
    "fear": ["무섭다", "불안", "걱정", "위험", "당황"],
    "disgust": ["싫다", "싫어하다", "싫증나다", "역겹다", "귀찮다", "재미없다"],
    "tired": ["피곤", "피곤하다", "졸리다", "힘들다", "못견디다"],
    "pain": ["아프다", "통증"],
    "surprise": ["놀라다", "신기", "대단하다"],
    "emphasis": ["급하다", "급하게", "조심"],
}
_WORD_KIND = {w: k for k, ws in EMOTION.items() for w in ws}

# 튜터가 보여 주는 표정 설명
FACE_TEXT = {
    "yn": "예/아니오 질문이라 눈썹을 올리고 눈을 크게 뜬 채 고개를 살짝 앞으로 내밀어요.",
    "wh": "무엇·어디·언제 같은 의문사 질문이라 눈썹을 모아 살짝 찌푸리고 고개를 조금 기울여요.",
    "neg": "부정하는 말이라 고개를 좌우로 저으며 얼굴을 살짝 찡그려요.",
    "happy": "밝은 표정으로 볼을 올리고 눈웃음을 지어요.",
    "sad": "눈썹 안쪽을 올리고 고개를 살짝 숙여 슬픈 표정을 지어요.",
    "sorry": "눈썹 안쪽을 올리고 고개를 살짝 숙여 미안한 표정을 지어요.",
    "angry": "눈썹을 모아 내리고 눈에 힘을 줘 화난 표정을 지어요.",
    "fear": "눈썹을 올리고 눈을 크게 떠 겁먹은 표정을 지어요.",
    "disgust": "콧등을 찡그리고 눈썹을 내려 싫은 표정을 지어요.",
    "tired": "눈꺼풀을 반쯤 내리고 힘없는 표정을 지어요.",
    "pain": "눈을 찡그리고 눈썹을 모아 아픈 표정을 지어요.",
    "surprise": "눈썹을 높이 올리고 눈을 크게 떠 놀란 표정을 지어요.",
    "emphasis": "눈을 조금 가늘게 뜨고 눈썹에 힘을 줘 급하고 강한 느낌을 살려요.",
}
GRAMMAR = ("yn", "wh", "neg")


def _base(word: str) -> str:
    return re.sub(r"[\d'’]+$", "", word or "")


def emotion_of(word: str) -> Optional[str]:
    return _WORD_KIND.get(word) or _WORD_KIND.get(_base(word))


def grammar_of(text: str, gloss: Sequence[str]) -> Optional[str]:
    """문장 전체의 문법 표정: 부정 > 의문사 질문 > 예/아니오 질문."""
    if not gloss:
        return None
    if any(_base(g) in NEG_WORDS for g in gloss) and len(gloss) > 1:
        return "neg"
    if _base(gloss[-1]) in WH_WORDS or any(_base(g) in WH_WORDS for g in gloss[-2:]):
        return "wh"
    if (text or "").strip().endswith("?"):
        return "yn"
    return None


def events(text: str, gloss: Sequence[str],
           spans: Optional[Sequence[Tuple[float, float]]] = None) -> Optional[List[dict]]:
    """아바타에 보낼 표정 구간 목록. start/end 는 동작 길이에 대한 비율(0~1), w 는 세기.
    spans: 글로스마다 (시작, 끝) 비율. 없으면 문장을 글로스 수로 고르게 나눈다."""
    if not gloss:
        return None
    n = len(gloss)
    if not spans or len(spans) != n:
        lo, hi = 0.1, 0.92
        spans = [(lo + (hi - lo) * i / n, lo + (hi - lo) * (i + 1) / n) for i in range(n)]
    out: List[dict] = []
    if n == 1:
        k = emotion_of(gloss[0])
        if k:
            out.append({"kind": k, "start": 0.05, "end": 0.97, "w": 1.0})
        elif _base(gloss[0]) in WH_WORDS:
            out.append({"kind": "wh", "start": 0.08, "end": 0.97, "w": 0.8})
        elif _base(gloss[0]) in NEG_WORDS:
            out.append({"kind": "neg", "start": 0.15, "end": 0.95, "w": 0.8})
        return out or None
    for g, (a, b) in zip(gloss, spans):
        k = emotion_of(g)
        if k:   # 단어 앞뒤로 조금 일찍 짓고 조금 늦게 푼다
            pad = 0.25 * (b - a) + 0.02
            out.append({"kind": k, "start": round(max(0.0, a - pad), 3), "end": round(min(1.0, b + pad), 3), "w": 0.85})
    gk = grammar_of(text, gloss)
    if gk == "neg":
        i = next(i for i, g in enumerate(gloss) if _base(g) in NEG_WORDS)
        out.append({"kind": "neg", "start": round(max(0.0, spans[i][0] - 0.05), 3), "end": 0.95, "w": 1.0})
    elif gk == "wh":   # 의문사가 나오는 단어 조금 앞부터 문장 끝까지
        i = max(i for i, g in enumerate(gloss) if _base(g) in WH_WORDS)
        i = min(i, n - 2) if n > 2 else i
        out.append({"kind": "wh", "start": round(max(0.0, spans[i][0] - 0.06), 3), "end": 0.97, "w": 1.0})
    elif gk == "yn":   # 예/아니오 질문은 마지막 두 단어에 걸쳐 (끝에서 눈썹을 올린다)
        i = max(0, n - 2)
        out.append({"kind": "yn", "start": round(max(0.0, spans[i][0] - 0.04), 3), "end": 0.97, "w": 1.0})
    return out or None


def face_note(gloss: Sequence[str], text: str = "") -> Tuple[Optional[str], Optional[str]]:
    """수업 화면에 보여 줄 (표정 이름, 설명). 문법 표정이 있으면 그것, 없으면 감정 표정."""
    gloss = list(gloss or [])
    gk = grammar_of(text, gloss) if len(gloss) > 1 else None
    if gk:
        return gk, FACE_TEXT[gk]
    for g in gloss:
        k = emotion_of(g)
        if k:
            return k, FACE_TEXT[k]
    if len(gloss) == 1:
        b = _base(gloss[0])
        if b in WH_WORDS:
            return "wh", "질문할 때 쓰는 말이라 눈썹을 모아 살짝 찌푸리고 고개를 조금 기울여요."
        if b in NEG_WORDS:
            return "neg", "부정하는 말이라 고개를 살짝 저으며 얼굴을 찡그려요."
    return None, None
