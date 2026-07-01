from backend.app.core.logging import get_logger

logger = get_logger("phrase_completion")

_TRAILING_CONJUNCTIONS = frozenset({
    "and", "or", "but", "nor", "yet", "so", "for", "because",
    "although", "though", "while", "whereas", "since", "unless",
    "until", "after", "before", "once", "than",
})

_TRAILING_PREPOSITIONS = frozenset({
    "of", "in", "for", "to", "with", "on", "at", "by", "from",
    "as", "into", "through", "during", "without", "between",
    "about", "against", "within", "around", "across", "after",
    "along", "among", "before", "behind", "below", "beneath",
    "beside", "beyond", "despite", "down", "inside", "near",
    "off", "onto", "outside", "over", "past", "throughout",
    "toward", "under", "underneath", "upon", "via", "within",
})

_TRAILING_DETERMINERS = frozenset({
    "the", "a", "an", "this", "that", "these", "those",
    "each", "every", "some", "any", "no", "both", "such",
})

_TRAILING_MODALS = frozenset({
    "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "is", "are", "was", "were",
    "been", "being", "has", "have", "had", "do", "does",
    "did", "am",
})

_INCOMPLETE_PATTERNS = [
    "according to",
    "because of",
    "in order to",
    "as well as",
    "rather than",
    "one of the",
    "part of the",
    "out of the",
    "in terms of",
    "with respect to",
    "in addition to",
    "due to the",
    "in front of",
    "in spite of",
    "in case of",
    "on behalf of",
    "as part of",
    "in the midst of",
    "in the context of",
    "on the basis of",
    "in the form of",
    "in the process of",
]

_MINOR_WORDS = frozenset({
    "there", "here", "then", "than", "this", "that",
    "some", "any", "all", "each", "every", "both",
    "few", "many", "much", "most", "several",
})


class PhraseCompletionDetector:
    """Detects whether text ends with an incomplete phrase.

    Commercial streaming ASR systems (Deepgram, Google) prevent committing
    text that ends with trailing conjunctions, prepositions, or other
    incomplete patterns. This prevents subtitles like "Bronze and..."
    """

    def __init__(self) -> None:
        self._incomplete_lower = [
            p.lower() for p in _INCOMPLETE_PATTERNS
        ]

    def is_complete(self, text: str) -> bool:
        """Returns True if the text is a complete phrase."""
        if not text or not text.strip():
            return True

        stripped = text.strip()
        words = stripped.split()
        if not words:
            return True

        last_word = words[-1].lower().rstrip(".,!?;:")
        if not last_word:
            if len(words) >= 2:
                last_word = words[-2].lower().rstrip(".,!?;:")
            else:
                return True

        if last_word in _TRAILING_CONJUNCTIONS:
            logger.debug("Incomplete: trailing conjunction '%s'", last_word)
            return False

        if last_word in _TRAILING_PREPOSITIONS:
            logger.debug("Incomplete: trailing preposition '%s'", last_word)
            return False

        if last_word in _TRAILING_DETERMINERS:
            logger.debug("Incomplete: trailing determiner '%s'", last_word)
            return False

        lowered = stripped.lower()
        for pattern in self._incomplete_lower:
            if lowered.endswith(pattern):
                logger.debug("Incomplete: trailing pattern '%s'", pattern)
                return False

        if len(words) == 1:
            single = words[0].lower().rstrip(".,!?;:")
            if len(single) <= 2 or single in _MINOR_WORDS:
                logger.debug("Incomplete: single short word '%s'", single)
                return False

        return True
