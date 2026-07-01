import numpy as np

from backend.app.buffers.ring_buffer import FrameRingBuffer, AudioFrame


class TestFrameRingBuffer:
    def test_init(self):
        buf = FrameRingBuffer(capacity_seconds=2.0, sample_rate=16000)
        assert buf.size == 0
        assert buf.duration == 0.0

    def test_push_and_size(self):
        buf = FrameRingBuffer(capacity_seconds=1.0, sample_rate=16000)
        frame = AudioFrame(data=np.zeros(4000, dtype=np.float32))
        buf.push(frame)
        assert buf.size == 1
        buf.push(frame)
        assert buf.size == 2

    def test_capacity_overflow(self):
        buf = FrameRingBuffer(capacity_seconds=0.5, sample_rate=16000)
        for _ in range(10):
            buf.push(AudioFrame(data=np.zeros(4000, dtype=np.float32)))
        assert buf.size == buf.capacity

    def test_get_recent_frames(self):
        buf = FrameRingBuffer(capacity_seconds=2.0, sample_rate=16000)
        for _ in range(8):
            buf.push(AudioFrame(data=np.zeros(4000, dtype=np.float32)))
        frames = buf.get_recent_frames(0.5)
        assert len(frames) == 2

    def test_get_recent_audio(self):
        buf = FrameRingBuffer(capacity_seconds=2.0, sample_rate=16000)
        audio = np.ones(4000, dtype=np.float32)
        buf.push(AudioFrame(data=audio))
        result = buf.get_recent_audio(0.5)
        assert result is not None
        assert len(result) == 4000

    def test_clear(self):
        buf = FrameRingBuffer(capacity_seconds=1.0, sample_rate=16000)
        for _ in range(5):
            buf.push(AudioFrame(data=np.zeros(4000, dtype=np.float32)))
        buf.clear()
        assert buf.size == 0
        assert buf.duration == 0.0
