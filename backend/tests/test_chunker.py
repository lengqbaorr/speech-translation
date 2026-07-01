import numpy as np

from backend.app.modules.audio_processor.chunker import AudioChunker


class TestAudioChunker:
    def test_init(self):
        chunker = AudioChunker()
        assert chunker.sample_rate == 16000
        assert chunker.target_duration == 2.0
        assert chunker._is_recording is False

    def test_process_frame_silence(self):
        chunker = AudioChunker(min_duration=0.1)
        frame = np.zeros(4000, dtype=np.float32)

        result = chunker.process_frame(frame, is_speech=False)
        assert result is None

    def test_process_frame_speech_below_target(self):
        chunker = AudioChunker(target_duration=1.0, min_duration=0.1)
        frame = np.random.randn(4000).astype(np.float32)

        result = chunker.process_frame(frame, is_speech=True)
        assert result is None

    def test_process_frame_speech_reaches_target(self):
        chunker = AudioChunker(target_duration=0.5, min_duration=0.1, sample_rate=16000)
        frame = np.random.randn(8000).astype(np.float32)

        result = chunker.process_frame(frame, is_speech=True)
        assert result is not None
        assert len(result) == 8000

    def test_process_frame_speech_ends_with_enough_audio(self):
        chunker = AudioChunker(target_duration=2.0, min_duration=0.1, sample_rate=16000)
        frame = np.random.randn(8000).astype(np.float32)

        chunker.process_frame(frame, is_speech=True)
        result = chunker.process_frame(frame, is_speech=False)
        assert result is not None

    def test_process_frame_speech_ends_too_short(self):
        chunker = AudioChunker(target_duration=2.0, min_duration=1.0, sample_rate=16000)
        frame = np.random.randn(4000).astype(np.float32)

        chunker.process_frame(frame, is_speech=True)
        result = chunker.process_frame(frame, is_speech=False)
        assert result is None

    def test_reset(self):
        chunker = AudioChunker()
        chunker._is_recording = True
        chunker._accumulated = [np.zeros(100)]
        chunker.reset()
        assert chunker._is_recording is False
        assert len(chunker._accumulated) == 0
