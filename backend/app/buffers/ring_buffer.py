import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from backend.app.core.logging import get_logger

logger = get_logger("buffers.ring")


@dataclass
class AudioFrame:
    data: np.ndarray
    timestamp: float = field(default_factory=time.time)
    is_speech: bool = False


class FrameRingBuffer:
    """Fixed-size circular buffer for audio frames.

    Provides O(1) insert and O(1) read. Automatically overwrites
    oldest frames when capacity is reached.
    """

    def __init__(self, capacity_seconds: float = 30.0, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.frame_duration = 0.25  # 250ms per frame
        self.capacity = int(capacity_seconds / self.frame_duration)
        self._buffer: list[Optional[AudioFrame]] = [None] * self.capacity
        self._head: int = 0
        self._count: int = 0

    def push(self, frame: AudioFrame) -> None:
        self._buffer[self._head] = frame
        self._head = (self._head + 1) % self.capacity
        if self._count < self.capacity:
            self._count += 1

    def get_recent_frames(self, seconds: float) -> list[AudioFrame]:
        n = min(int(seconds / self.frame_duration), self._count)
        frames = []
        for i in range(n):
            idx = (self._head - n + i) % self.capacity
            if self._buffer[idx] is not None:
                frames.append(self._buffer[idx])
        return frames

    def get_recent_audio(self, seconds: float) -> Optional[np.ndarray]:
        frames = self.get_recent_frames(seconds)
        if not frames:
            return None
        return np.concatenate([f.data for f in frames])

    def get_speech_context(self, max_chars: int = 200) -> str:
        return ""

    @property
    def size(self) -> int:
        return self._count

    @property
    def duration(self) -> float:
        return self._count * self.frame_duration

    def clear(self) -> None:
        self._buffer = [None] * self.capacity
        self._head = 0
        self._count = 0
