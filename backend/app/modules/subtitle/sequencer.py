import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional

from backend.app.core.logging import get_logger

logger = get_logger("sequencer")

_MAX_BUFFER_SIZE = 20
_EMIT_TIMEOUT_SEC = 10.0


@dataclass
class SequencedItem:
    segment_id: int
    data: dict
    created_at: float


class SequenceManager:
    """Ensures ordered emission of translated subtitles.

    The problem: ASR commits sentences in order, but translation
    latency varies. Although the pipeline has a single translation
    worker (FIFO), timing variances in NLLB and async queuing can
    theoretically cause out-of-order delivery.

    This module:
    1. Assigns a monotonically increasing segment_id to each item
    2. Tracks the next expected segment_id for emission
    3. Buffers items that arrive out of order
    4. Emits only when the next expected ID is available
    5. Timeout: forces emission if item waits > 10s in buffer
    6. Max buffer: drops oldest if buffer exceeds 20 entries

    Commercial systems (Deepgram, Azure) all implement sequence
    numbering to guarantee ordered delivery to the client.
    """

    def __init__(
        self,
        max_buffer: int = _MAX_BUFFER_SIZE,
        emit_timeout: float = _EMIT_TIMEOUT_SEC,
    ) -> None:
        self._next_id: int = 0
        self._next_emit: int = 0
        self._buffer: dict[int, SequencedItem] = {}
        self._max_buffer = max_buffer
        self._emit_timeout = emit_timeout
        self._emit_callback = None
        self._retracted_ids: set[int] = set()

    def set_emit_callback(self, callback) -> None:
        self._emit_callback = callback

    async def push(self, data: dict) -> int:
        """Assign a segment_id to data and queue for ordered emission."""
        segment_id = self._next_id
        self._next_id += 1

        if segment_id in self._retracted_ids:
            self._retracted_ids.discard(segment_id)
            logger.debug("Retracted segment_id=%d, skipping", segment_id)
            return segment_id

        item = SequencedItem(segment_id=segment_id, data=data, created_at=time.time())
        self._buffer[item.segment_id] = item

        self._enforce_max_buffer()
        await self._try_emit()
        return item.segment_id

    async def retract(self, segment_id: int) -> None:
        """Retract a segment_id: drop from buffer if pending, or flag
        if push hasn't happened yet."""
        if segment_id in self._buffer:
            self._buffer.pop(segment_id)
            logger.debug("Retracted pending segment_id=%d from buffer", segment_id)
        else:
            self._retracted_ids.add(segment_id)
            logger.debug("Flagged segment_id=%d for retraction on arrival", segment_id)

    async def force_emit_stale(self) -> None:
        """Emit any item that has been waiting longer than the timeout."""
        now = time.time()
        stale_ids = [
            sid for sid, item in self._buffer.items()
            if now - item.created_at > self._emit_timeout
        ]
        for sid in sorted(stale_ids):
            if sid in self._buffer:
                item = self._buffer.pop(sid)
                if self._emit_callback:
                    item.data["segment_id"] = item.segment_id
                    try:
                        await self._emit_callback(item.data)
                    except Exception as e:
                        logger.error("Force-emit error segment_id=%d: %s", item.segment_id, e)
                logger.warning("Force-emitted segment_id=%d after timeout", sid)

    async def _try_emit(self) -> None:
        """Emit all buffered items that are now in order."""
        while self._next_emit in self._buffer:
            item = self._buffer.pop(self._next_emit)
            if self._emit_callback and item.segment_id not in self._retracted_ids:
                item.data["segment_id"] = item.segment_id
                await self._emit_callback(item.data)
            self._next_emit += 1
            logger.debug("Emitted segment_id=%d", item.segment_id)

        stale = await self.force_emit_stale()

    def _enforce_max_buffer(self) -> None:
        while len(self._buffer) > self._max_buffer:
            oldest_sid = min(self._buffer.keys())
            self._buffer.pop(oldest_sid)
            logger.warning("Dropped segment_id=%d: buffer overflow", oldest_sid)

    def reset(self) -> None:
        self._next_id = 0
        self._next_emit = 0
        self._buffer.clear()
        self._retracted_ids.clear()
