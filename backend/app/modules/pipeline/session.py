import time
import uuid
from dataclasses import dataclass, field

from backend.app.buffers.ring_buffer import FrameRingBuffer, AudioFrame
from backend.app.metrics.collector import SessionMetrics
from backend.app.models.asr_result import CommittedSentence


@dataclass
class TranscriptEntry:
    text: str
    timestamp: float = field(default_factory=time.time)
    duration: float = 0.0


@dataclass
class TranslationEntry:
    original: str
    translated: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class SubtitleEntry:
    id: int = 0
    original: str = ""
    translated: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    is_active: bool = True


class StreamingSession:
    def __init__(self, sample_rate: int = 16000) -> None:
        self.session_id: str = uuid.uuid4().hex[:12]
        self.created_at: float = time.time()

        self.frame_ring_buffer: FrameRingBuffer = FrameRingBuffer(
            capacity_seconds=30.0, sample_rate=sample_rate
        )
        self.sample_rate: int = sample_rate

        self.transcript_history: list[TranscriptEntry] = []
        self.last_transcript: str = ""

        self.translation_history: list[TranslationEntry] = []

        self.subtitle_history: list[SubtitleEntry] = []
        self._next_subtitle_id: int = 0

        self._next_segment_id: int = 0

        self.metrics: SessionMetrics = SessionMetrics(session_id=self.session_id)

    def next_segment_id(self) -> int:
        self._next_segment_id += 1
        return self._next_segment_id

    def add_transcript(self, text: str, duration: float = 0.0) -> TranscriptEntry:
        entry = TranscriptEntry(text=text, duration=duration)
        self.transcript_history.append(entry)
        self.last_transcript = text
        if len(self.transcript_history) > 100:
            self.transcript_history = self.transcript_history[-100:]
        return entry

    def add_translation(self, original: str, translated: str) -> TranslationEntry:
        entry = TranslationEntry(original=original, translated=translated)
        self.translation_history.append(entry)
        if len(self.translation_history) > 100:
            self.translation_history = self.translation_history[-100:]
        return entry

    def add_subtitle(
        self,
        original: str,
        translated: str,
        speech_start: float = 0.0,
        speech_end: float = 0.0,
    ) -> SubtitleEntry:
        self._deactivate_all()
        self._next_subtitle_id += 1

        if speech_start > 0 and speech_end > 0:
            start = speech_start
            end = speech_end
        else:
            start = time.time()
            end = start

        entry = SubtitleEntry(
            id=self._next_subtitle_id,
            original=original,
            translated=translated,
            start_time=start,
            end_time=end,
            is_active=True,
        )
        self.subtitle_history.append(entry)
        if len(self.subtitle_history) > 50:
            self.subtitle_history = self.subtitle_history[-50:]
        return entry

    def get_asr_context(self) -> str:
        recent = self.transcript_history[-2:]
        return " ".join(t.text for t in recent)

    def get_display_window(self, window_size: int = 10) -> list[SubtitleEntry]:
        return self.subtitle_history[-window_size:]

    def _deactivate_all(self) -> None:
        for s in self.subtitle_history:
            s.is_active = False

    def reset(self) -> None:
        self.frame_ring_buffer.clear()
        self.transcript_history.clear()
        self.last_transcript = ""
        self.translation_history.clear()
        self.subtitle_history.clear()
        self._next_subtitle_id = 0
        self.metrics.reset()
