import pytest
import numpy as np

from backend.app.core.config import load_config, AppConfig
from backend.app.modules.audio_processor.chunker import AudioChunker


@pytest.fixture
def config() -> AppConfig:
    return load_config()


@pytest.fixture
def sample_audio() -> np.ndarray:
    return np.random.randn(16000).astype(np.float32)


@pytest.fixture
def chunker() -> AudioChunker:
    return AudioChunker()
