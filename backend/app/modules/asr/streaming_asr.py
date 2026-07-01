import time
from typing import Optional

import numpy as np

from backend.app.core.logging import get_logger
from backend.app.models.asr_result import ASRResult, CommittedSentence
from backend.app.modules.asr.transcript_stabilizer import (
    TranscriptStabilizer,
    StabilizationConfig,
)

logger = get_logger("streaming_asr")


class StreamingASR:
    """Streaming ASR with sliding window and timestamp-aware buffer trimming.

    Runs ASR every step_duration on the last window_duration of audio.
    After commitment, trims audio buffer using word end timestamps.
    Uses TranscriptStabilizer with Two-Tier commit policy.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        window_duration: float = 5.0,
        step_duration: float = 0.5,
        stabilization_config: Optional[StabilizationConfig] = None,
    ):
        self.sample_rate = sample_rate
        self.window_duration = window_duration
        self.step_duration = step_duration

        self._audio_buffer: list[np.ndarray] = []
        self._last_asr_time: float = 0
        self._total_audio_consumed: float = 0.0

        self.stabilizer = TranscriptStabilizer(stabilization_config)

    def add_frame(self, audio_frame: np.ndarray) -> None:
        self._audio_buffer.append(audio_frame)

    def should_run_asr(self) -> bool:
        return time.time() - self._last_asr_time >= self.step_duration

    def get_window_audio(self) -> Optional[np.ndarray]:
        if not self._audio_buffer:
            return None
        audio = np.concatenate(self._audio_buffer)
        if len(audio) < self.sample_rate:
            return None
        return audio

    def get_window_start_offset(self) -> float:
        return self._total_audio_consumed

    def process_transcript(self, result: ASRResult) -> list[CommittedSentence]:
        """Process ASR result through stabilizer. Returns committed sentences."""
        self._last_asr_time = time.time()

        if not result.text or not result.text.strip():
            return []

        committed = self.stabilizer.process_transcript(result)

        for sentence in committed:
            self._trim_buffer_after_commit(sentence.end_timestamp)
            logger.info(
                "Stable sentence (conf=%.0f%%): %s",
                sentence.confidence * 100,
                sentence.text[:80],
            )

        return committed

    def flush_pending(self) -> list[CommittedSentence]:
        """Flush pending text on speech end."""
        committed = self.stabilizer.flush()

        for sentence in committed:
            self._trim_buffer_after_commit(sentence.end_timestamp)
            logger.info("Flush committed: %s", sentence.text[:80])

        return committed

    def get_asr_context(self) -> str:
        return self.stabilizer.get_asr_context()

    def get_translation_context(self) -> str:
        return self.stabilizer.get_translation_context()

    def get_tentative_text(self) -> str:
        return self.stabilizer.get_tentative_text()

    def get_committed_text(self) -> str:
        return self.stabilizer.get_committed_text()

    def reset(self) -> None:
        self._audio_buffer.clear()
        self._last_asr_time = 0
        self._total_audio_consumed = 0.0
        self.stabilizer.reset()

    def _trim_buffer_after_commit(self, end_timestamp: float) -> None:
        epsilon = 0.2
        cutoff_time = max(end_timestamp - epsilon, 0.0)
        cutoff_samples = int(cutoff_time * self.sample_rate)

        removed_samples = 0
        removed_frames = 0
        while self._audio_buffer and removed_samples < cutoff_samples:
            frame = self._audio_buffer.pop(0)
            removed_samples += len(frame)
            removed_frames += 1

        self._total_audio_consumed += removed_samples / self.sample_rate

        if removed_frames > 0:
            logger.debug(
                "Trimmed %d frames (%.1fs) from buffer. Buffer: %d frames",
                removed_frames,
                removed_samples / self.sample_rate,
                len(self._audio_buffer),
            )

        self._enforce_max_buffer()

    def _enforce_max_buffer(self) -> None:
        max_samples = int(self.window_duration * self.sample_rate * 2)
        current = sum(len(f) for f in self._audio_buffer)
        while current > max_samples and self._audio_buffer:
            removed = self._audio_buffer.pop(0)
            current -= len(removed)
