from fastapi import APIRouter

from app.services.tutor.curriculum import KSL_DESCRIPTIONS, catalog

router = APIRouter(prefix="/curriculum", tags=["curriculum"])


@router.get("")
async def get_curriculum():
    """학습 모드, 단어 묶음, 상황 시나리오, 프리토킹 주제 (웹 앱 화면 구성용)"""
    return catalog()


@router.get("/describe")
async def describe(word: str):
    """단어의 수어 동작 설명 (데이터 수집 '내 손 등록' 화면용)"""
    return {"word": word, "description": KSL_DESCRIPTIONS.get(word, "")}
