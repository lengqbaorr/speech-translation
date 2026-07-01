import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from backend.app.core.logging import get_logger

logger = get_logger("dedup")

_DEFAULT_TIME_WINDOW = 5.0
_DEFAULT_NGRAM_SIZE = 3
_DEFAULT_NGRAM_THRESHOLD = 0.7
_DEFAULT_HISTORY_SIZE = 10


@dataclass
class TranslationRecord:
    original_text: str
    translated_text: str
    created_at: float
    ngram_hash: int = 0


class DeduplicationLayer:
    """Multi-level deduplication for translated subtitles.

    The problem: refinement cycles produce the same (or near-identical)
    Vietnamese translation multiple times because the ASR text changed
    slightly but the translation didn't. This module prevents re-emitting
    content that was already shown.

    Three levels of dedup:

    1. Exact match (hash): skip if translated text hash matches any
       of the last N emitted translations
    2. N-gram overlap (content): skip if translated text shares ≥ 70%
       3-gram overlap with any recently emitted translation
    3. Time window: skip if identical original English text was
       translated within the last 5 seconds

    Commercial systems: YouTube/Google use hash-based dedup with
    a sliding window. Deepgram uses `speech_final` flags to prevent
    re-emitting the same utterance. Azure uses `ResultReason` types.
    """

    def __init__(
        self,
        time_window: float = _DEFAULT_TIME_WINDOW,
        ngram_size: int = _DEFAULT_NGRAM_SIZE,
        ngram_threshold: float = _DEFAULT_NGRAM_THRESHOLD,
        max_history: int = _DEFAULT_HISTORY_SIZE,
    ) -> None:
        self._time_window = time_window
        self._ngram_size = ngram_size
        self._ngram_threshold = ngram_threshold
        self._history: deque[TranslationRecord] = deque(maxlen=max_history)
        self._hash_set: set[int] = set()

    def is_duplicate(self, original: str, translated: str) -> bool:
        """Check if a translation is a duplicate of recently emitted content.

        Returns True if duplicate (should skip), False if unique (should emit).
        """
        now = time.time()
        trans_hash = hash(translated.strip().lower())

        if trans_hash in self._hash_set:
            logger.debug("Dedup hash hit: '%.40s'", translated[:40])
            return True

        self._prune_expired(now)

        ngrams = self._build_ngrams(translated.strip().lower())
        for record in list(self._history):
            record_ngrams = self._build_ngrams(record.translated_text.lower())
            overlap = self._compute_ngram_overlap(ngrams, record_ngrams)
            if overlap >= self._ngram_threshold:
                logger.debug(
                    "Dedup n-gram: overlap=%.2f '%.40s' == '%.40s'",
                    overlap, translated[:40], record.translated_text[:40],
                )
                return True

            if original.strip().lower() == record.original_text.strip().lower():
                if now - record.created_at < self._time_window:
                    logger.debug(
                        "Dedup time-window: '%s' re-emitted within %.1fs",
                        original[:40], self._time_window,
                    )
                    return True

        return False

    def record(self, original: str, translated: str) -> None:
        """Record a translation as having been emitted."""
        trans_hash = hash(translated.strip().lower())
        record = TranslationRecord(
            original_text=original,
            translated_text=translated,
            created_at=time.time(),
            ngram_hash=trans_hash,
        )
        self._history.append(record)
        self._hash_set.add(trans_hash)
        if len(self._hash_set) > 100:
            self._rebuild_hash_set()

    def reset(self) -> None:
        self._history.clear()
        self._hash_set.clear()

    def _prune_expired(self, now: float) -> None:
        while self._history and now - self._history[0].created_at > self._time_window * 4:
            expired = self._history.popleft()
            if expired.ngram_hash in self._hash_set:
                self._hash_set.discard(expired.ngram_hash)

    def _build_ngrams(self, text: str) -> set[tuple[str, ...]]:
        words = text.split()
        if len(words) < self._ngram_size:
            return {tuple(words)}
        ngrams: set[tuple[str, ...]] = set()
        for i in range(len(words) - self._ngram_size + 1):
            ngrams.add(tuple(words[i:i + self._ngram_size]))
        return ngrams

    def _compute_ngram_overlap(
        self, ngrams_a: set, ngrams_b: set,
    ) -> float:
        if not ngrams_a or not ngrams_b:
            return 0.0
        intersection = ngrams_a & ngrams_b
        return len(intersection) / max(len(ngrams_a), len(ngrams_b))

    def _rebuild_hash_set(self) -> None:
        self._hash_set = {r.ngram_hash for r in self._history}
