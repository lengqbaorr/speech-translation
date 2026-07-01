import time
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class SubtitleEvent:
    event_type: str
    entry: Optional["SubtitleEntry"] = None
    timestamp: float = 0.0


class SubtitleManager:
    def __init__(self, max_history: int = 50) -> None:
        self.max_history = max_history
        self._subtitles: list["SubtitleEntry"] = []
        self._event_handlers: list[Callable] = []
        self._next_id: int = 0

    def on_event(self, handler: Callable) -> None:
        self._event_handlers.append(handler)

    def add(self, original: str, translated: str) -> "SubtitleEntry":
        self._deactivate_all()
        self._next_id += 1
        from backend.app.modules.pipeline.session import SubtitleEntry

        entry = SubtitleEntry(
            id=self._next_id,
            original=original,
            translated=translated,
            start_time=time.time(),
            is_active=True,
        )
        self._subtitles.append(entry)
        self._trim()
        self._emit(SubtitleEvent(event_type="added", entry=entry, timestamp=time.time()))
        return entry

    def get_display(self, window_size: int = 10) -> list["SubtitleEntry"]:
        return self._subtitles[-window_size:]

    def get_all(self) -> list["SubtitleEntry"]:
        return list(self._subtitles)

    def clear(self) -> None:
        self._subtitles.clear()
        self._emit(SubtitleEvent(event_type="cleared", timestamp=time.time()))

    def _deactivate_all(self) -> None:
        for s in self._subtitles:
            if s.is_active:
                s.is_active = False

    def _trim(self) -> None:
        if len(self._subtitles) > self.max_history:
            self._subtitles = self._subtitles[-self.max_history:]

    def _emit(self, event: SubtitleEvent) -> None:
        for handler in self._event_handlers:
            try:
                handler(event)
            except Exception:
                pass
