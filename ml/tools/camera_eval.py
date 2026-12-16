"""
카메라 전용 인식 오프라인 평가 — 실제 서버 코드(fusion·engine·sentence)에 녹화한 손 좌표를 그대로 흘려 넣는다
=========================================================================================================
서버를 켜지 않고 server/app 의 클래스를 그대로 불러 쓴다. 시계(time.time)는 프레임 시각으로 바꿔 끼운다.

입력 손 좌표:
  - client/tools/extract_video.html 결과 JSON  ({frames:[{t, right:{lm,wlm,score}, left}]})
  - ml/tools/extract_raw_landmarks.py 결과 NPZ  (img/world/score)

server/ 를 작업 폴더로 실행해야 한다 (모델 경로가 server/ml/models 기준).
  cd server && python ../ml/tools/camera_eval.py ...   (각 평가 스크립트가 이 모듈을 import 해서 씀)
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np

SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "server")
sys.path.insert(0, os.path.abspath(SERVER))


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now


CLOCK = FakeClock()


def _patch_time():
    import app.services.recognition.engine as eng
    import app.services.recognition.sentence as sen

    class _T:
        time = staticmethod(CLOCK.time)
        perf_counter = staticmethod(CLOCK.time)

    eng.time = _T
    sen.time = _T


# ───────────────────────── 손 좌표 읽기 ─────────────────────────

def load_frames(path: str) -> List[dict]:
    """→ [{t, right:{lm(21,3), wlm(21,3), score}|None, left:…}] (30fps)"""
    if path.endswith(".npz"):
        d = np.load(path)
        img, world, score = d["img"].astype(np.float32), d["world"].astype(np.float32), d["score"].astype(np.float32)
        out = []
        for t in range(len(img)):
            fr = {"t": t / 30.0}
            for side, key in ((0, "right"), (1, "left")):
                fr[key] = ({"lm": img[t, side], "wlm": world[t, side], "score": float(score[t, side])}
                           if score[t, side] > 0 else None)
            out.append(fr)
        return out
    d = json.load(open(path, encoding="utf-8"))
    out = []
    for f in d["frames"]:
        fr = {"t": f["t"]}
        for key in ("right", "left"):
            h = f.get(key)
            fr[key] = ({"lm": np.array(h["lm"], np.float32), "wlm": np.array(h["wlm"], np.float32),
                        "score": float(h["score"])} if h else None)
        out.append(fr)
    return out


def sensor_frame(fr: dict, seq: int, t0: float = 1000.0, aspect: float = 4.0 / 3.0):
    from app.models.schemas.sensor import SensorFrame

    def vis(h, name):
        if h is None:
            return None
        return {"landmarks": [{"x": float(a), "y": float(b), "z": float(c)} for a, b, c in h["lm"]],
                "world_landmarks": [{"x": float(a), "y": float(b), "z": float(c)} for a, b, c in h["wlm"]],
                "confidence": min(1.0, max(0.0, h["score"])), "handedness": name, "fps": 30.0,
                "aspect": aspect}

    return SensorFrame(timestamp=t0 + fr["t"], sequence=seq, session_id="eval",
                       camera=vis(fr["right"], "Right"), camera_left=vis(fr["left"], "Left"))


# ───────────────────────── 단어 ─────────────────────────

def run_word_engine(frames: List[dict], t0: float = 1000.0) -> List[dict]:
    """HybridRecognitionEngine 상태 기계를 그대로 돌려 분류가 일어난 순간마다 {t, window, probs, label} 을 모은다"""
    _patch_time()
    from app.services.recognition.engine import HybridRecognitionEngine
    eng = HybridRecognitionEngine()
    outs = []
    loop = asyncio.new_event_loop()
    for i, fr in enumerate(frames):
        CLOCK.now = t0 + fr["t"]
        sf = sensor_frame(fr, i, t0)
        res = loop.run_until_complete(eng.process_frame(sf))
        if res is not None and not res.is_partial:
            outs.append({"t": fr["t"], "window": eng._last_window, "probs": getattr(eng, "last_probs", None),
                         "label": res.text, "cands": res.candidates,
                         "cam_window": eng._last_cam_window, "cam_ts": eng._last_cam_ts})
    loop.close()
    return outs


def deck_judge_baseline(probs: np.ndarray, exp: str, words: List[str], margin: float = 1.5):
    """session.py _target_accept 와 같은 규칙 (맞춤 녹화 없음). → (통과, 수업 단어 중 1등)"""
    from app.services.recognition.engine import VOCAB_INDEX
    words = [w for w in words if w in VOCAB_INDEX]
    ranked = sorted(words, key=lambda w: probs[VOCAB_INDEX[w]], reverse=True)
    p1, p2 = probs[VOCAB_INDEX[ranked[0]]], probs[VOCAB_INDEX[ranked[1]]]
    ok = ranked[0] == exp and float(p1 / max(p2, 1e-12)) >= margin
    return ok, ranked[0]


# ───────────────────────── 문장 ─────────────────────────

def run_sentence(frames: List[dict], allowed: Optional[set] = None, t0: float = 1000.0) -> List[dict]:
    """서버와 같이: fusion 으로 136 피처 → SentenceRecognizer.push (손 내림/멈춤으로 문장 끝)"""
    _patch_time()
    from app.services.sync.fusion import SensorFusionModule
    from app.services.recognition.sentence import SentenceRecognizer
    fus = SensorFusionModule()
    sr = SentenceRecognizer()
    outs = []
    for i, fr in enumerate(frames + [{"t": frames[-1]["t"] + k / 30.0, "right": None, "left": None}
                                     for k in range(1, 45)]):
        CLOCK.now = t0 + fr["t"]
        ff = fus.push_frame(sensor_frame(fr, i, t0))
        g = sr.push(ff.fused_features, bool(np.abs(ff.vision_features).sum() > 0), timestamp=ff.timestamp,
                    allowed=allowed)
        if g:
            outs.append({"t": fr["t"], "gloss": g, "conf": sr.last_confidence})
    return outs


def fused_sequence(frames: List[dict], t0: float = 1000.0, aspect: float = 4.0 / 3.0, loc: bool = False) -> np.ndarray:
    """프레임마다 서버 fusion 의 136 피처 (쉬는 손 채우기 포함). loc=True 면 손 위치 8 을 붙여 144"""
    from app.services.sync.fusion import SensorFusionModule
    fus = SensorFusionModule()
    out = []
    for i, fr in enumerate(frames):
        ff = fus.push_frame(sensor_frame(fr, i, t0, aspect))
        out.append(np.concatenate([ff.fused_features, ff.loc_features]) if loc else ff.fused_features)
    return np.stack(out).astype(np.float32)
