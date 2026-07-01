import asyncio
from typing import Optional

import numpy as np
from faster_whisper import WhisperModel

from backend.app.core.config import ASRConfig
from backend.app.core.exceptions import ASRError, ModelLoadError
from backend.app.core.logging import get_logger
from backend.app.interfaces.base_asr import BaseASR
from backend.app.models.asr_result import ASRResult, SegmentInfo, WordInfo

logger = get_logger("asr")


class FasterWhisperASR(BaseASR):
    def __init__(self, config: ASRConfig) -> None:
        self.config = config
        self.model: Optional[WhisperModel] = None

    def load_model(self) -> None:
        try:
            logger.info(
                "Loading Faster-Whisper model: %s on %s (int8=%s)",
                self.config.model_size,
                self.config.device,
                self.config.compute_type,
            )
            self.model = WhisperModel(
                self.config.model_size,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )
            logger.info("Faster-Whisper model loaded successfully")
        except Exception as e:
            raise ModelLoadError(f"faster-whisper ({self.config.model_size})") from e

    def _transcribe_sync(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        window_start_offset: float = 0.0,
    ) -> ASRResult:
        if self.model is None:
            raise ASRError("Model not loaded. Call load_model() first.")

        lang = language or self.config.language

        segments, info = self.model.transcribe(
            audio,
            language=lang,
            beam_size=self.config.beam_size,
            best_of=self.config.best_of,
            vad_filter=True,
            word_timestamps=True,
            initial_prompt=initial_prompt,
            condition_on_previous_text=True,
            no_speech_threshold=0.4,
            log_prob_threshold=-0.5,
        )

        result_segments: list[SegmentInfo] = []

        for segment in segments:
            if segment.no_speech_prob > 0.6 and segment.avg_logprob < -1.0:
                logger.debug(
                    "Skipping segment: no_speech=%.2f avg_logprob=%.2f",
                    segment.no_speech_prob,
                    segment.avg_logprob,
                )
                continue

            if segment.compression_ratio > 2.4:
                logger.debug(
                    "Skipping segment: compression_ratio=%.2f (hallucination)",
                    segment.compression_ratio,
                )
                continue

            words = []
            if segment.words:
                for w in segment.words:
                    words.append(WordInfo(
                        word=w.word,
                        start=w.start,
                        end=w.end,
                        probability=w.probability,
                    ))

            result_segments.append(SegmentInfo(
                text=segment.text.strip(),
                start=segment.start,
                end=segment.end,
                avg_logprob=segment.avg_logprob,
                no_speech_prob=segment.no_speech_prob,
                compression_ratio=segment.compression_ratio,
                words=words,
            ))

        full_text = " ".join(s.text for s in result_segments)

        result = ASRResult(
            text=full_text,
            segments=result_segments,
            window_start_offset=window_start_offset,
            language=info.language,
            language_probability=info.language_probability,
            duration=info.duration,
        )

        logger.debug(
            "Transcribed (%.1fs audio): %d segments, %d words, avg_logprob=%.2f",
            result.duration,
            len(result_segments),
            len(result.all_words),
            result.avg_logprob,
        )

        return result

    async def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        window_start_offset: float = 0.0,
    ) -> ASRResult:
        try:
            result = await asyncio.to_thread(
                self._transcribe_sync, audio, language, initial_prompt, window_start_offset
            )
            logger.debug("Transcribed: %s", result.text[:100] if result.text else "(empty)")
            return result
        except Exception as e:
            raise ASRError(f"Transcription failed: {str(e)}") from e

    def unload_model(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            logger.info("Faster-Whisper model unloaded")
