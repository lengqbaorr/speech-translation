import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from backend.app.core.logging import get_logger

logger = get_logger("stability_detector")


@dataclass
class HypothesisSnapshot:
    text: str
    word_texts: list[str]
    timestamp: float
    word_count: int


@dataclass
class StabilityInfo:
    full_text: str
    full_word_texts: list[str]
    stable_prefix: str
    stable_word_texts: list[str]
    unstable_suffix: str
    unstable_word_texts: list[str]
    stable_count: int
    stable_duration: float
    is_stable: bool


class StabilityDetector:
    """Tracks ASR hypotheses across sliding windows and identifies
    the stable prefix that has not changed for N consecutive windows.

    This is the core of Google/Deepgram-style streaming ASR:
    - Hypotheses are tracked across windows
    - Only the prefix that remains identical across ≥N windows
      is considered "stable" and eligible for commit
    - The unstable suffix continues to update on every window
    - This prevents premature commits like "There are all."

    Commercial systems:
    - Google Live Transcribe: uses "speech event" detection,
      text is shown as interim until a stable boundary is found
    - Deepgram: uses `speech_final` + stability count
    - Azure: uses `ResultReason.RecognizingSpeech` (interim)
      vs `ResultReason.RecognizedSpeech` (final)

    Key insight: Do NOT commit text just because confidence is high.
    Commit only when the SAME text appears across multiple windows.
    """

    def __init__(
        self,
        max_history: int = 10,
        min_stable_windows: int = 3,
        min_stable_duration: float = 2.0,
        stability_word_threshold: float = 0.95,
        word_similarity_threshold: float = 0.92,
    ) -> None:
        self._history: deque[HypothesisSnapshot] = deque(maxlen=max_history)
        self._min_stable_windows = min_stable_windows
        self._min_stable_duration = min_stable_duration
        self._stability_word_threshold = stability_word_threshold
        self._word_similarity_threshold = word_similarity_threshold
        self._stable_prefix = ""
        self._stable_word_texts: list[str] = []
        self._stable_count = 0
        self._stable_start_time = 0.0
        self._last_text = ""

    def add_hypothesis(self, text: str, word_texts: list[str]) -> StabilityInfo:
        """Add a new hypothesis from the latest ASR window.

        Computes the stable prefix — the portion of text that has
        remained identical across consecutive windows.
        """
        if not text or not text.strip():
            return self._empty_info()

        cleaned = text.strip()
        snapshot = HypothesisSnapshot(
            text=cleaned,
            word_texts=[w.strip().lower() for w in word_texts],
            timestamp=time.time(),
            word_count=len(word_texts),
        )
        self._history.append(snapshot)

        stable_prefix, stable_words = self._compute_stable_prefix(cleaned, word_texts)

        if stable_prefix != self._stable_prefix:
            self._stable_prefix = stable_prefix
            self._stable_word_texts = stable_words
            self._stable_count = 1
            self._stable_start_time = time.time()
        else:
            self._stable_count += 1

        self._last_text = cleaned

        unstable_suffix, unstable_words = self._compute_unstable_suffix(
            cleaned, word_texts, stable_prefix, stable_words,
        )

        stable_duration = time.time() - self._stable_start_time
        is_stable = self._is_stable(stable_duration)

        return StabilityInfo(
            full_text=cleaned,
            full_word_texts=[w.strip() for w in word_texts],
            stable_prefix=stable_prefix,
            stable_word_texts=stable_words,
            unstable_suffix=unstable_suffix,
            unstable_word_texts=unstable_words,
            stable_count=self._stable_count,
            stable_duration=stable_duration,
            is_stable=is_stable,
        )

    def reset(self) -> None:
        self._history.clear()
        self._stable_prefix = ""
        self._stable_word_texts = []
        self._stable_count = 0
        self._stable_start_time = 0.0
        self._last_text = ""

    def _compute_stable_prefix(
        self, current_text: str, current_words: list[str],
    ) -> tuple[str, list[str]]:
        """Find the longest common prefix across recent hypotheses.

        Uses word-level alignment: count how many words from the
        start are identical across ≥ min_stable_windows consecutive
        windows.
        """
        if len(self._history) < 2:
            return "", []

        current_lower = [w.strip().lower() for w in current_words]

        max_prefix_len = 0
        for i, snapshot in enumerate(self._history):
            prev_lower = snapshot.word_texts
            prefix_len = 0
            min_len = min(len(prev_lower), len(current_lower))
            for j in range(min_len):
                if prev_lower[j] == current_lower[j]:
                    prefix_len += 1
                else:
                    break
            if i == 0:
                max_prefix_len = prefix_len
            else:
                max_prefix_len = min(max_prefix_len, prefix_len)

        stable_words = current_words[:max_prefix_len]
        stable_text = " ".join(w.strip() for w in stable_words).strip()
        return stable_text, stable_words

    def _compute_unstable_suffix(
        self, text: str, words: list[str],
        stable_prefix: str, stable_words: list[str],
    ) -> tuple[str, list[str]]:
        if not stable_words:
            return text, words
        suffix_words = words[len(stable_words):]
        suffix_text = " ".join(w.strip() for w in suffix_words).strip()
        return suffix_text, suffix_words

    def _is_stable(self, duration: float) -> bool:
        if self._stable_count >= self._min_stable_windows:
            logger.debug(
                "Stable: count=%d >= %d, duration=%.1fs",
                self._stable_count, self._min_stable_windows, duration,
            )
            return True
        if duration >= self._min_stable_duration and self._stable_count >= 2:
            logger.debug(
                "Stable: duration=%.1fs >= %.1fs (count=%d)",
                duration, self._min_stable_duration, self._stable_count,
            )
            return True
        return False

    def _empty_info(self) -> StabilityInfo:
        return StabilityInfo(
            full_text="", full_word_texts=[],
            stable_prefix="", stable_word_texts=[],
            unstable_suffix="", unstable_word_texts=[],
            stable_count=0, stable_duration=0.0, is_stable=False,
        )
