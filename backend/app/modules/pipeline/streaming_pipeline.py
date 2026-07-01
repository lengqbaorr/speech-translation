import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from backend.app.core.config import AppConfig
from backend.app.core.logging import get_logger
from backend.app.modules.vad.silero_vad import SileroVAD
from backend.app.modules.asr.faster_whisper import FasterWhisperASR
from backend.app.modules.translation.nllb_translator import NLLBTranslator

logger = get_logger("pipeline")


@dataclass
class TranslationResult:
    id: int = 0
    original_text: str = ""
    translated_text: str = ""
    source_lang: str = "eng"
    target_lang: str = "vie"
    asr_latency_ms: float = 0.0
    translation_latency_ms: float = 0.0
    e2e_latency_ms: float = 0.0


class StreamingPipeline:
    """Holds models and config. Actual pipeline logic is in ws_handler workers."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

        self.vad = SileroVAD(
            threshold=config.vad.threshold,
            min_speech_duration=config.vad.min_speech_duration,
            max_speech_duration=config.vad.max_speech_duration,
        )

        self.asr = FasterWhisperASR(config.asr)
        self.translator = NLLBTranslator(config.translation)

    def load_models(self) -> None:
        logger.info("Loading all models...")
        self.vad.load_model()
        self.asr.load_model()
        self.translator.load_model()
        logger.info("All models loaded successfully")

    def reset(self) -> None:
        self.vad.reset()
