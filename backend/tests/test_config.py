from backend.app.core.config import load_config, AppConfig


class TestConfig:
    def test_load_default(self):
        config = load_config()
        assert isinstance(config, AppConfig)
        assert config.server.port == 8000
        assert config.asr.model_size == "base"
        assert config.asr.beam_size == 1
        assert config.asr.best_of == 1

    def test_asr_timestamps_config(self):
        config = load_config()
        assert config.asr.word_timestamps is True
        assert config.asr.confidence_threshold == -1.0
        assert config.asr.compression_ratio_threshold == 2.4
        assert config.asr.no_speech_threshold == 0.6

    def test_vad_config(self):
        config = load_config()
        assert config.vad.threshold == 0.5
        assert config.vad.silence_duration == 0.3
        assert config.vad.min_speech_duration == 0.2

    def test_translation_config(self):
        config = load_config()
        assert config.translation.max_length == 128
        assert config.translation.source_lang == "eng"
        assert config.translation.target_lang == "vie"
        assert config.translation.context_enabled is False
        assert config.translation.context_max_length == 200

    def test_pipeline_config(self):
        config = load_config()
        assert config.pipeline.window_duration == 5.0
        assert config.pipeline.step_duration == 0.5

    def test_transcript_config(self):
        config = load_config()
        assert config.transcript.stable_windows == 3
        assert config.transcript.similarity_threshold == 0.92
        assert config.transcript.commit_on_sentence_end is True
        assert config.transcript.max_tentative_length == 300
        assert config.transcript.tier1_min_prefix_length == 20
        assert config.transcript.tier1_require_identical is True
        assert config.transcript.min_commit_delay == 1.5
        assert config.transcript.min_commit_confidence == 0.90
        assert config.transcript.context_buffer_size == 0
