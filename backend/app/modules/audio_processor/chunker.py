from typing import List, Optional

import numpy as np

from backend.app.core.logging import get_logger

logger = get_logger("audio_processor")


class AudioChunker:
    """Time-based audio chunker for streaming ASR.

    Accumulates audio frames and finalizes chunks at fixed time intervals
    (default 2s) instead of waiting for silence detection. This ensures
    consistent latency regardless of speech patterns.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        target_duration: float = 2.0,
        min_duration: float = 0.3,
    ):
        self.sample_rate = sample_rate
        self.target_duration = target_duration
        self.min_duration = min_duration

        self._accumulated: List[np.ndarray] = []
        self._is_recording = False

    def process_frame(
        self,
        audio_frame: np.ndarray,
        is_speech: bool,
    ) -> Optional[np.ndarray]:
        if is_speech:
            if not self._is_recording:
                self._is_recording = True
                self._accumulated = []
                logger.debug("Speech started, accumulating frames")

            self._accumulated.append(audio_frame)

            duration = self._get_duration()

            if duration >= self.target_duration:
                logger.debug("Target duration reached: %.2fs", duration)
                return self._finalize()
        else:
            if self._is_recording:
                duration = self._get_duration()

                if duration >= self.min_duration:
                    logger.debug("Speech ended, finalizing: %.2fs", duration)
                    return self._finalize()
                else:
                    logger.debug("Chunk too short (%.2fs), discarding", duration)
                    self._accumulated.clear()
                    self._is_recording = False

        return None

    def reset(self) -> None:
        self._accumulated.clear()
        self._is_recording = False

    def _finalize(self) -> Optional[np.ndarray]:
        if not self._accumulated:
            return None

        chunk = np.concatenate(self._accumulated)
        duration = len(chunk) / self.sample_rate

        self._accumulated.clear()
        self._is_recording = False

        return chunk

    def _get_duration(self) -> float:
        total = sum(len(f) for f in self._accumulated)
        return total / self.sample_rate
