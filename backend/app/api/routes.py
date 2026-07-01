from fastapi import APIRouter, HTTPException

from backend.app.core.config import load_config

router = APIRouter()


@router.get("/health")
async def health_check():
    return {"status": "ok", "service": "speech-translation"}


@router.get("/config")
async def get_config():
    config = load_config()
    return {
        "server": config.server.model_dump(),
        "asr": config.asr.model_dump(),
        "translation": config.translation.model_dump(),
        "audio": config.audio.model_dump(),
        "vad": config.vad.model_dump(),
    }
