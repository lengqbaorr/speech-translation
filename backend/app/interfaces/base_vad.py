from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class BaseVAD(ABC):
    @abstractmethod
    def load_model(self) -> None:
        pass

    @abstractmethod
    def detect_speech(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> bool:
        pass

    @abstractmethod
    def reset(self) -> None:
        pass
