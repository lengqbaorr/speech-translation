import re

from backend.app.core.logging import get_logger

logger = get_logger("sentence_boundary")

_END_MARKS = frozenset({'.', '!', '?'})

_MIN_SENTENCE_WORDS = 5

_CONTINUATION_WORDS = frozenset({
    "and", "or", "but", "so", "yet", "for", "nor",
    "because", "although", "unless", "however", "therefore",
    "moreover", "furthermore", "meanwhile", "subsequently",
    "consequently", "also", "then", "thus", "hence", "accordingly",
    "such", "which", "that", "this", "these", "those",
})

_TRAILING_VERBS = frozenset({
    "is", "are", "was", "were", "been", "being",
    "has", "have", "had", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "need", "dare", "ought",
    "am",
})

_TRAILING_PREPOSITIONS = frozenset({
    "in", "on", "at", "of", "to", "for", "with", "by",
    "from", "about", "into", "through", "during", "before",
    "after", "above", "below", "between", "under", "over",
})

_SUFFIX_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bsuch as\s*$", re.IGNORECASE),
    re.compile(r"\bin order to\s*$", re.IGNORECASE),
    re.compile(r"\baccording to\s*$", re.IGNORECASE),
    re.compile(r"\bas well as\s*$", re.IGNORECASE),
    re.compile(r"\bin addition to\s*$", re.IGNORECASE),
    re.compile(r"\bdue to\s*$", re.IGNORECASE),
    re.compile(r"\bincluding\s*$", re.IGNORECASE),
]


class SentenceBoundaryDetector:
    """Detects whether text represents a complete sentence boundary.

    Whisper often inserts periods mid-sentence or omits them at actual
    boundaries. This module combines multiple signals:

    1. Ends with sentence punctuation (., !, ?)
    2. Has minimum word count (≥ 3)
    3. Last word is not a trailing verb, conjunction, or preposition
    4. If text ends with punctuation but next word (if available) starts
       lowercase, it's likely a mid-sentence period
    5. Suffix patterns ("such as", "in order to") indicate incompleteness
    """

    def is_sentence_boundary(self, text: str) -> bool:
        if not text or not text.strip():
            return False

        stripped = text.strip()
        words = stripped.split()

        if len(words) < _MIN_SENTENCE_WORDS:
            logger.debug("Not boundary: too few words (%d)", len(words))
            return False

        last_char = stripped[-1]
        if last_char not in _END_MARKS:
            logger.debug("Not boundary: no ending punctuation")
            return False

        last_word = words[-1].lower().rstrip(".,!?;:")
        if not last_word:
            return False

        if last_word in _TRAILING_VERBS:
            logger.debug("Not boundary: trailing verb '%s'", last_word)
            return False

        if last_word in _TRAILING_PREPOSITIONS:
            logger.debug("Not boundary: trailing preposition '%s'", last_word)
            return False

        if last_word in _CONTINUATION_WORDS:
            logger.debug("Not boundary: trailing continuation word '%s'", last_word)
            return False

        for pattern in _SUFFIX_PATTERNS:
            if pattern.search(stripped):
                logger.debug("Not boundary: incomplete suffix pattern")
                return False

        if not self._has_main_clause(stripped):
            logger.debug("Not boundary: no main clause detected")
            return False

        return True

    def is_sentence_boundary_with_next(
        self, text: str, next_text: str,
    ) -> bool:
        """Enhanced check that considers the next window's text.

        If the text after the ending mark starts with a lowercase word,
        the period is likely spurious — reject the boundary.
        """
        if not self.is_sentence_boundary(text):
            return False

        if not next_text or not next_text.strip():
            return True

        next_stripped = next_text.strip()
        next_first = next_stripped.split()[0] if next_stripped else ""

        if next_first and next_first[0].islower():
            logger.debug(
                "Not boundary: next word '%s' starts lowercase (continuation)",
                next_first,
            )
            return False

        return True

    def find_sentence_boundaries(self, text: str) -> list[int]:
        """Find character indices where sentences end.

        More robust than splitting on periods because:
        - Rejects period + lowercase continuation
        - Rejects trailing verbs
        """
        boundaries = []
        if not text:
            return boundaries

        cleaned = text.strip()
        candidates = self._find_punctuation_candidates(cleaned)

        for idx in candidates:
            before = cleaned[:idx].strip()
            after = cleaned[idx + 1:].strip()

            if not before:
                continue

            if not self.is_sentence_boundary(before):
                continue

            if after:
                next_first = after.split()[0] if after else ""
                if next_first and next_first[0].islower():
                    continue

            boundaries.append(idx)

        return boundaries

    def _has_main_clause(self, text: str) -> bool:
        """Check if the text contains a plausible main clause (subject + verb)."""
        import re as _re
        words_lower = _re.sub(r"[^\w\s]", "", text.lower()).split()

        subject_markers = {"i", "you", "he", "she", "it", "we", "they",
                           "this", "that", "these", "those",
                           "who", "what", "which",
                           "there", "here"}

        has_subject_marker = any(w.strip(".,!?;:") in subject_markers for w in text.lower().split())
        has_main_verb = any(w.strip(".,!?;:") in {
            "is", "are", "am", "was", "were", "been",
            "have", "has", "had",
            "do", "does", "did",
            "can", "could", "will", "would", "shall", "should",
            "may", "might", "must",
            "get", "got", "make", "made", "take", "took",
            "say", "said", "go", "went", "see", "saw",
            "know", "think", "want", "need", "use",
            "become", "became", "seem", "appear", "feel",
            "called", "means", "refer", "refers", "referred",
            "provide", "provides", "provided",
            "require", "requires", "required",
            "include", "includes", "included",
            "jump", "jumps", "jumped", "jumping",
            "run", "ran", "running",
            "walk", "walked", "walking",
            "work", "worked", "working",
            "live", "lived", "living",
            "talk", "talked", "talking",
            "speak", "spoke", "spoken",
            "tell", "told",
            "ask", "asked",
            "help", "helped",
            "find", "found",
            "keep", "kept",
            "leave", "left",
            "set", "set",
            "put", "put",
            "bring", "brought",
            "buy", "bought",
            "come", "came", "come",
            "give", "gave", "given",
        } for w in text.lower().split())

        if not has_subject_marker and not has_main_verb:
            logger.debug("No subject marker or main verb detected")
            return False

        if len(words_lower) <= 4 and len(words_lower) > 0:
            last_three = " ".join(words_lower[-3:])
            short_words = [w for w in last_three.split() if len(w) <= 3]
            if len(short_words) == len(last_three.split()) >= 3:
                logger.debug("Short tail: last 3 words all ≤ 3 chars")
                return False

        return True

    def _find_punctuation_candidates(self, text: str) -> list[int]:
        candidates = []
        for i, char in enumerate(text):
            if char in _END_MARKS:
                next_char = text[i + 1] if i + 1 < len(text) else ""
                if not next_char or next_char in (" ", "\n", "\r", ""):
                    candidates.append(i)
        return candidates
