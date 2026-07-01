from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class BaseASR(ABC):
    @abstractmethod
    def load_model(self) -> None:
        pass

    @abstractmethod
    async def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> str:
        pass

    @abstractmethod
    def unload_model(self) -> None:
        pass
