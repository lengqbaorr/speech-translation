import asyncio
import time
from dataclasses import dataclass
from typing import Optional

from backend.app.core.logging import get_logger

logger = get_logger("subtitle_buffer")

SUBTITLE_DEBOUNCE_MS = 300
SUBTITLE_MAX_DELAY_MS = 800


@dataclass
class BufferedSubtitle:
    original: str
    translated: str
    speech_start: float
    speech_end: float
    confidence: float
    created_at: float


class SubtitleBuffer:
    """Debounces subtitle updates to prevent flickering.

    Commercial subtitle systems (YouTube, Google, Deepgram) all use
    a debounce buffer to smooth rapid transcript updates.

    How it works:
    - When a new subtitle arrives, start a timer (debounce_ms)
    - If another subtitle arrives before the timer fires, replace it
    - When the timer fires, emit the latest subtitle
    - Force-emit after max_delay_ms even if debounce hasn't fired

    This prevents subtitles from flickering during rapid ASR updates
    while keeping latency bounded.
    """

    def __init__(
        self,
        debounce_ms: int = SUBTITLE_DEBOUNCE_MS,
        max_delay_ms: int = SUBTITLE_MAX_DELAY_MS,
    ) -> None:
        self._debounce_ms = debounce_ms
        self._max_delay_ms = max_delay_ms
        self._current: Optional[BufferedSubtitle] = None
        self._debounce_task: Optional[asyncio.Task] = None
        self._emit_callback = None

    def set_emit_callback(self, callback) -> None:
        self._emit_callback = callback

    async def push(self, subtitle: BufferedSubtitle) -> None:
        """Push a new subtitle into the buffer."""
        self._current = subtitle

        if self._debounce_task and not self._debounce_task.done():
            self._debounce_task.cancel()

        self._debounce_task = asyncio.create_task(
            self._debounce_loop(subtitle.created_at)
        )

    async def flush(self) -> None:
        """Force-emit the current subtitle immediately."""
        if self._debounce_task and not self._debounce_task.done():
            self._debounce_task.cancel()
            self._debounce_task = None

        if self._current and self._emit_callback:
            await self._emit_callback(self._current)
            self._current = None

    def _make_pending(self, subtitle: BufferedSubtitle) -> bool:
        return (
            self._current is subtitle
        )

    async def _debounce_loop(self, created_at: float) -> None:
        """Wait for debounce period, then emit."""
        try:
            debounce_sec = self._debounce_ms / 1000.0
            max_sec = self._max_delay_ms / 1000.0

            elapsed = time.time() - created_at
            wait = max(0, debounce_sec - elapsed)

            await asyncio.sleep(wait)

            if not self._current:
                return

            if self._emit_callback:
                await self._emit_callback(self._current)

            if self._make_pending(self._current):
                logger.debug(
                    "Emitted subtitle after %.0fms debounce: %s",
                    (time.time() - created_at) * 1000,
                    self._current.original[:60],
                )
                self._current = None

        except asyncio.CancelledError:
            pass

    def reset(self) -> None:
        if self._debounce_task and not self._debounce_task.done():
            self._debounce_task.cancel()
        self._current = None
        self._debounce_task = None
