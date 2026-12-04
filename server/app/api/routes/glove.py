"""센서 장갑 보정 — 손을 편 자세와 주먹 자세의 센서 값을 재서 저장한다 (기기 점검 화면)."""
from fastapi import APIRouter, HTTPException

from app.services.recognition import glove

router = APIRouter(prefix="/glove", tags=["glove"])


@router.post("/calibrate/{pose}")
async def calibrate(pose: str, seconds: float = 2.0):
    if pose not in ("open", "fist"):
        raise HTTPException(400, "pose 는 open 또는 fist")
    done = {}
    for side in ("R", "L"):
        avg = glove.raw_average(side, seconds)
        if avg is not None:
            data = glove.save_calibration(side, pose, avg)
            done[side] = {"raw": [round(v) for v in avg], "calibrated": side in data}
    if not done:
        raise HTTPException(409, "연결된 장갑에서 들어온 값이 없어요")
    return done


@router.get("/calibration")
async def calibration():
    data = glove._calibration()
    return {side: data[side] for side in ("R", "L") if side in data}
