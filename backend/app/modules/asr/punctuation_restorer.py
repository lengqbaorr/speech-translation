import re

from backend.app.core.logging import get_logger

logger = get_logger("punctuation_restorer")

_ELLIPSIS_RE = re.compile(r"\.{2,}")
_MULTI_SPACE_RE = re.compile(r" {2,}")
_SENTENCE_SPLIT_RE = re.compile(r"([.!?])\s*")
_TRAILING_DOT_RE = re.compile(r"\.$")


class PunctuationRestorer:
    """Post-processes ASR text to restore proper punctuation and capitalization.

    Whisper often produces:
    - Spurious ellipsis ("...")
    - Mid-sentence periods ("Government agencies.")
    - Missing capitalization at sentence starts
    - Trailing periods on non-sentences

    Commercial systems (Deepgram, Google, Azure) all run a
    post-processing step for punctuation restoration and true-casing.
    """

    def restore(self, text: str) -> str:
        if not text:
            return text

        text = text.strip()
        text = self._remove_ellipsis(text)
        text = self._normalize_spaces(text)
        text = self._remove_mid_sentence_periods(text)
        text = self._capitalize_sentences(text)

        return text.strip()

    def _remove_ellipsis(self, text: str) -> str:
        return _ELLIPSIS_RE.sub(".", text)

    def _normalize_spaces(self, text: str) -> str:
        text = text.replace("\n", " ")
        return _MULTI_SPACE_RE.sub(" ", text)

    def _remove_mid_sentence_periods(self, text: str) -> str:
        parts = _SENTENCE_SPLIT_RE.split(text)
        result = []
        for i in range(0, len(parts) - 2, 2):
            segment = parts[i]
            mark = parts[i + 1]
            next_word = parts[i + 2].strip().split()[0] if parts[i + 2].strip() else ""

            if mark and next_word and next_word[0].islower():
                result.append(segment + " " + next_word)
                parts[i + 2] = " ".join(parts[i + 2].strip().split()[1:])
            else:
                result.append(segment + mark)
        if parts[-1].strip():
            result.append(parts[-1])
        return "".join(result)

    def _capitalize_sentences(self, text: str) -> str:
        if not text:
            return text
        result = []
        i = 0
        while i < len(text):
            result.append(text[i])
            if text[i] in ".!?" and i + 1 < len(text):
                i += 1
                while i < len(text) and text[i] in " \t\n\r":
                    result.append(text[i])
                    i += 1
                if i < len(text):
                    result.append(text[i].upper())
                else:
                    break
            i += 1
        return "".join(result)

    def _ensure_trailing_period(self, text: str) -> str:
        if text and text[-1] not in ".!?":
            return text + "."
        return text
