from pathlib import Path
from typing import Optional

from pydantic import BaseModel
from pydantic_settings import BaseSettings
import yaml


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False


class ASRConfig(BaseModel):
    model_size: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    language: Optional[str] = None
    beam_size: int = 1
    best_of: int = 1
    word_timestamps: bool = True
    confidence_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    no_speech_threshold: float = 0.6


class TranslationConfig(BaseModel):
    model_name: str = "facebook/nllb-200-distilled-600M"
    source_lang: str = "eng"
    target_lang: str = "vie"
    max_length: int = 128
    device: str = "cpu"
    context_enabled: bool = True
    context_max_length: int = 200


class AudioConfig(BaseModel):
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 4000


class VADConfig(BaseModel):
    threshold: float = 0.5
    silence_duration: float = 0.3
    min_speech_duration: float = 0.2
    max_speech_duration: float = 30.0


class PipelineConfig(BaseModel):
    queue_max_size: int = 100
    num_workers: int = 2
    window_duration: float = 5.0
    step_duration: float = 0.5


class TranscriptConfig(BaseModel):
    stable_windows: int = 3
    similarity_threshold: float = 0.92
    commit_on_sentence_end: bool = True
    max_tentative_length: int = 300
    tier1_min_prefix_length: int = 20
    tier1_require_identical: bool = True
    min_commit_delay: float = 1.5
    max_tentative_delay: float = 4.0
    min_commit_confidence: float = 0.90
    force_commit_confidence: float = 0.70
    enable_refinement: bool = True
    refine_overlap_threshold: float = 0.3
    refine_confidence_gap: float = 0.05
    context_buffer_size: int = 0
    min_stable_windows: int = 3
    min_stable_duration: float = 2.0
    stability_word_threshold: float = 0.95


class AppConfig(BaseSettings):
    server: ServerConfig = ServerConfig()
    asr: ASRConfig = ASRConfig()
    translation: TranslationConfig = TranslationConfig()
    audio: AudioConfig = AudioConfig()
    vad: VADConfig = VADConfig()
    pipeline: PipelineConfig = PipelineConfig()
    transcript: TranscriptConfig = TranscriptConfig()

    model_config = {"env_prefix": "ST_"}


def load_config(config_path: Optional[Path] = None) -> AppConfig:
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "configs" / "default.yaml"

    if config_path.exists():
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)
        return AppConfig(**data)

    return AppConfig()
