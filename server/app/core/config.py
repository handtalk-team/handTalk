"""
Central configuration — all env-var driven so values never live in code.
Copy server/.env.example → server/.env and fill in the blanks.
"""

import os

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8-sig",  # BOM 있는 .env(PowerShell 5.1)도 읽기
        case_sensitive=False,
    )

    # ── App ─────────────────────────────────────────────────────────────────
    APP_NAME: str = "handTalk API"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # ── Database ─────────────────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite+aiosqlite:///./handtalk.db"

    # ── Redis ─────────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"

    # ── JWT ───────────────────────────────────────────────────────────────────
    JWT_SECRET: str = "change-me-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60 * 24 * 7     # 1 week

    # ── LLM Provider ─────────────────────────────────────────────────────────
    # "ollama"  : 완전 무료, 로컬 실행 (기본값)
    # "groq"    : 무료 클라우드 API (GROQ_API_KEY 필요, 속도 매우 빠름)
    # "claude"  : Anthropic Claude (ANTHROPIC_API_KEY 필요, 유료)
    LLM_PROVIDER: str = "ollama"
    # 연습 목표 단어가 인식 후보 몇 등 안에 들면 맞힌 것으로 볼지
    TARGET_TOPK: int = 10
    # 단어 연습 판정: 수업 단어 중 목표가 1등이고 2등보다 이 배수 이상 높으면 통과
    TARGET_DECK_MARGIN: float = 1.5
    # 연습 때 분류한 구간을 ml/practice_windows 에 저장 (인식 조정용)
    SAVE_PRACTICE_WINDOWS: bool = False
    # 프리토킹: 이보다 확신이 낮은 인식은 말로 보지 않는다 (손을 그냥 움직일 때 엉뚱한 단어로 답하는 것 방지)
    FREE_TALK_WORD_MIN_CONF: float = 0.5
    FREE_TALK_SENTENCE_MIN_CONF: float = 0.4
    # claude_code: 이 컴퓨터에 로그인된 Claude Code 를 요청마다 실행
    CLAUDE_CODE_PATH: str = ""
    CLAUDE_CODE_MODEL: str = ""
    CLAUDE_CODE_TIMEOUT: float = 40.0

    # Ollama 설정 (로컬 무료)
    OLLAMA_BASE_URL: str = "http://localhost:11434/v1"
    OLLAMA_MODEL: str = "llama3.2"           # ollama run llama3.2

    # Groq 설정 (무료 클라우드, console.groq.com에서 발급)
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.1-8b-instant"  # 또는 llama-3.3-70b-versatile

    # Anthropic 설정 (유료, 선택사항)
    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_MODEL: str = "claude-sonnet-4-6"

    LLM_MAX_TOKENS: int = 512

    # ── Recognition ──────────────────────────────────────────────────────────
    # Path to the ONNX model file.  If missing, the rule-based fallback is used.
    ONNX_MODEL_PATH: str = "ml/models/sign_recognizer.onnx"
    # Sliding window length (frames) fed to the recogniser
    WINDOW_SIZE: int = 60
    # Minimum softmax probability to accept a recognition result
    RECOGNITION_THRESHOLD: float = 0.70
    # Minimum number of frames that must be in the window before inference runs
    MIN_WINDOW_FRAMES: int = 30

    # ── Sensor quality thresholds ─────────────────────────────────────────────
    # Below these values the modal is down-weighted in fusion
    VISION_CONFIDENCE_MIN: float = 0.30
    GLOVE_QUALITY_MIN: float = 0.40

    # ── Camera ────────────────────────────────────────────────────────────────
    # OpenCV camera index for local webcam (0 = built-in laptop cam)
    CAMERA_INDEX: int = 0
    CAMERA_WIDTH: int = 640
    CAMERA_HEIGHT: int = 480
    CAMERA_FPS: int = 30
    # MediaPipe 손 검출/추적 최소 점수. 글러브 착용 손은 맨손보다 점수가 낮아
    # 기본값 0.5에서 0.3으로 낮춤 (오검출이 많으면 다시 올리세요)
    HAND_DETECTION_CONFIDENCE: float = 0.30

    # ── Glove (USB Serial) ────────────────────────────────────────────────────
    # Serial port for the ESP32 right-hand glove.  Leave empty to disable.
    # macOS example: /dev/cu.usbserial-0001
    # Linux example: /dev/ttyUSB0
    GLOVE_PORT_RIGHT: str = ""
    GLOVE_PORT_LEFT: str = ""
    GLOVE_BAUD_RATE: int = 115200

    # ── Mock glove ────────────────────────────────────────────────────────────
    # Hz at which the mock glove generates packets
    MOCK_GLOVE_HZ: int = 50
    # Whether to use the mock glove when no BLE device is connected
    USE_MOCK_GLOVE: bool = True

    # ── CORS ──────────────────────────────────────────────────────────────────
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:8080"]


@lru_cache
def get_settings() -> Settings:
    return Settings()


def local_or(rel: str, fallback: str) -> str:
    """시연용 묶음처럼 server/ml/models 아래에 파일이 있으면 그걸, 없으면 이 PC 의 기본 위치를 쓴다"""
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "ml", "models", rel))
    return here if os.path.exists(here) else fallback
