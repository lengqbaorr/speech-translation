import re

from backend.app.core.logging import get_logger

logger = get_logger("text_cleaner")

_STUTTER_RE = re.compile(r"\b[a-zA-Z]-+\s*")
_MERGED_SENTENCE_RE = re.compile(r"([.!?])\s*(?=[A-Z])")
_SINGLE_LETTER_WORD_RE = re.compile(r"\b[a-zA-Z]\b")
_REPEATED_WORD_RE = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)
_TRAILING_HYPHEN_RE = re.compile(r"\b\w+-\s*$")


class TextCleaner:
    """Cleans ASR text artifacts before translation.

    Whisper produces various artifacts in streaming mode:
    - Stutters: "a-", "to-", "redu-" (partial words from window edges)
    - Merged sentences: "help.The" (no space after period)
    - Single-letter fragments: "a", "I" (isolated from split words)
    - Repeated words: "the the", "is is" (from overlapping windows)
    - Trailing hyphens: "redu-" (incomplete word at window boundary)

    This is a standard preprocessing step in commercial systems.
    Deepgram applies "smart formatting" (auto-capitalization,
    number formatting, profanity filtering) as a post-processing layer.
    Google Cloud STT offers "speech adaptation" and automatic
    punctuation as built-in features.

    This module bridges the gap for Faster-Whisper which lacks
    built-in output formatting.
    """

    def clean(self, text: str) -> str:
        """Clean ASR text artifacts. Returns cleaned text."""
        if not text:
            return text

        text = self._remove_stutters(text)
        text = self._split_merged_sentences(text)
        text = self._remove_trailing_hyphens(text)
        text = self._remove_repeated_words(text)
        text = self._normalize_whitespace(text)

        return text.strip()

    def _remove_stutters(self, text: str) -> str:
        """Remove single-letter + hyphen stutters like 'a-', 'to-', 'redu-'."""
        return _STUTTER_RE.sub("", text)

    def _split_merged_sentences(self, text: str) -> str:
        """Add space after period+uppercase where missing.

        Example: "help.The" -> "help. The"
        """
        return _MERGED_SENTENCE_RE.sub(r"\1 ", text)

    def _remove_trailing_hyphens(self, text: str) -> str:
        """Remove trailing hyphens at window boundaries."""
        return _TRAILING_HYPHEN_RE.sub("", text)

    def _remove_repeated_words(self, text: str) -> str:
        """Remove immediately repeated words."""
        prev = ""
        while True:
            result = _REPEATED_WORD_RE.sub(r"\1", text)
            if result == prev:
                break
            prev = result
            text = result
        return text

    def _normalize_whitespace(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text.strip()
