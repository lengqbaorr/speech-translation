from abc import ABC, abstractmethod
from typing import Optional


class BaseTranslator(ABC):
    @abstractmethod
    def load_model(self) -> None:
        pass

    @abstractmethod
    async def translate(
        self,
        text: str,
        source_lang: str = "eng",
        target_lang: str = "vie",
        context: Optional[str] = None,
    ) -> str:
        pass

    @abstractmethod
    def unload_model(self) -> None:
        pass
