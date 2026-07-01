from typing import Optional

import numpy as np
import torch

from backend.app.core.logging import get_logger
from backend.app.interfaces.base_vad import BaseVAD

logger = get_logger("vad")

VAD_SAMPLE_SIZE = 512


class SileroVAD(BaseVAD):
    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration: float = 0.5,
        max_speech_duration: float = 30.0,
    ):
        self.threshold = threshold
        self.min_speech_duration = min_speech_duration
        self.max_speech_duration = max_speech_duration
        self.model: Optional[torch.jit.ScriptModule] = None
        self._is_speech = False
        self._speech_start_time: float = 0.0

    def load_model(self) -> None:
        logger.info("Loading Silero VAD model...")
        self.model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        logger.info("Silero VAD model loaded successfully")

    def detect_speech(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> bool:
        if self.model is None:
            raise RuntimeError("VAD model not loaded. Call load_model() first.")

        max_prob = 0.0
        num_windows = max(1, len(audio) // VAD_SAMPLE_SIZE)

        for i in range(num_windows):
            start = i * VAD_SAMPLE_SIZE
            end = start + VAD_SAMPLE_SIZE
            window = audio[start:end]

            if len(window) < VAD_SAMPLE_SIZE:
                window = np.pad(window, (0, VAD_SAMPLE_SIZE - len(window)))

            audio_tensor = torch.from_numpy(window).float().unsqueeze(0)
            prob = self.model(audio_tensor, sample_rate).item()
            if prob > max_prob:
                max_prob = prob

        is_speech = max_prob >= self.threshold

        if is_speech and not self._is_speech:
            self._is_speech = True
            logger.info("Speech STARTED, prob=%.3f", max_prob)
        elif not is_speech and self._is_speech:
            self._is_speech = False
            logger.info("Speech ENDED, prob=%.3f", max_prob)

        return is_speech

    def reset(self) -> None:
        self._is_speech = False
        self._speech_start_time = 0.0
        if self.model is not None:
            self.model.reset_states()
