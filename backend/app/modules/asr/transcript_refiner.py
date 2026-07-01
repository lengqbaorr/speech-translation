from dataclasses import dataclass, field
from typing import Optional

from backend.app.core.logging import get_logger
from backend.app.models.asr_result import ASRResult, CommittedSentence, WordInfo

logger = get_logger("transcript_refiner")


@dataclass
class RefinementEvent:
    old_sentence: CommittedSentence
    new_sentence: CommittedSentence
    index: int
    requires_retranslation: bool = True
    retract_segment_id: Optional[int] = None


_RE_CONTINUATION_WORDS = frozenset({
    "and", "or", "but", "so", "yet", "for", "nor",
    "because", "although", "unless", "however", "therefore",
    "moreover", "furthermore", "nevertheless", "nonetheless",
    "meanwhile", "subsequently", "consequently",
    "also", "then", "thus", "hence", "accordingly",
})

_MIN_WORDS_FOR_RETRANSLATION = 5
_MIN_CONFIDENCE_GAP_FOR_RETRANSLATION = 0.10


class TranscriptRefiner:
    """Refines committed transcripts when better ASR results arrive.

    Key features:
    - Temporal overlap detection: finds committed sentences that cover
      the same time range as a new sentence
    - Continuation merging: sentences starting with "and"/"or"/"but"
      are merged back into the previous sentence
    - Smart re-translation: refinement only triggers re-translation
      if text changed by ≥ 5 words OR confidence improved by ≥ 0.10
    - Retraction support: each RefinementEvent can carry a
      retract_segment_id so the SequenceManager can retract the old
      emission before the new one is sent
    """

    def __init__(
        self,
        max_history: int = 5,
        overlap_threshold: float = 0.3,
        confidence_gap: float = 0.05,
        enable_merge: bool = True,
        min_words_for_retranslation: int = _MIN_WORDS_FOR_RETRANSLATION,
        min_confidence_gap_for_retranslation: float = _MIN_CONFIDENCE_GAP_FOR_RETRANSLATION,
    ) -> None:
        self._history: list[CommittedSentence] = []
        self._history_ids: dict[int, int] = {}  # index -> segment_id
        self._max_history = max_history
        self._overlap_threshold = overlap_threshold
        self._confidence_gap = confidence_gap
        self._enable_merge = enable_merge
        self._min_words_for_retranslation = min_words_for_retranslation
        self._min_confidence_gap_for_retranslation = min_confidence_gap_for_retranslation
        self._next_segment_id: int = 0

    def add_committed(
        self, sentence: CommittedSentence, segment_id: Optional[int] = None,
    ) -> list[RefinementEvent]:
        """Add a committed sentence. Returns refinement events.

        If a refinement doesn't change the text enough to warrant
        re-translation, requires_retranslation=False.
        """
        refinements: list[RefinementEvent] = []

        if self._enable_merge and self._is_continuation(sentence):
            merged = self._merge_with_previous(sentence)
            if merged:
                old = self._history[-1]
                old_id = self._history_ids.get(len(self._history) - 1)
                needs_re = self._needs_retranslation(old.text, merged.text, old.confidence, merged.confidence)
                refinements.append(RefinementEvent(
                    old_sentence=old,
                    new_sentence=merged,
                    index=len(self._history) - 1,
                    requires_retranslation=needs_re,
                    retract_segment_id=old_id if needs_re else None,
                ))
                self._history[-1] = merged
                if self._trim_history():
                    return refinements
                return refinements

        overlaps = self._find_temporal_overlaps(sentence)
        for old_idx, overlap_ratio in overlaps:
            old = self._history[old_idx]
            if self._should_replace(old, sentence, overlap_ratio):
                old_id = self._history_ids.get(old_idx)
                needs_re = self._needs_retranslation(old.text, sentence.text, old.confidence, sentence.confidence)
                if not needs_re:
                    logger.debug(
                        "Skipping re-translation: text changed by < %d words "
                        "and confidence gap < %.2f",
                        self._min_words_for_retranslation,
                        self._min_confidence_gap_for_retranslation,
                    )
                refinements.append(RefinementEvent(
                    old_sentence=old,
                    new_sentence=sentence,
                    index=old_idx,
                    requires_retranslation=needs_re,
                    retract_segment_id=old_id if needs_re else None,
                ))
                self._history[old_idx] = sentence
                if self._trim_history():
                    return refinements
                return refinements

        assigned_id = segment_id if segment_id is not None else self._next_segment_id
        self._next_segment_id = max(self._next_segment_id, assigned_id + 1)
        self._history.append(sentence)
        self._history_ids[len(self._history) - 1] = assigned_id
        self._trim_history()
        return refinements

    def get_context(self, max_chars: int = 500) -> str:
        """Get recent committed text for translation context."""
        texts = [s.text for s in self._history[-3:]]
        combined = " ".join(texts)
        if len(combined) > max_chars:
            combined = combined[-max_chars:]
        return combined

    def reset(self) -> None:
        self._history.clear()
        self._history_ids.clear()
        self._next_segment_id = 0

    def _is_continuation(self, sentence: CommittedSentence) -> bool:
        if not self._history:
            return False
        text = sentence.text.strip().lower()
        first_word = text.split()[0] if text else ""
        first_word = first_word.rstrip(".,!?;:")
        return first_word in _RE_CONTINUATION_WORDS

    def _merge_with_previous(self, sentence: CommittedSentence) -> Optional[CommittedSentence]:
        if not self._history:
            return None
        prev = self._history[-1]
        merged_text = prev.text.rstrip(".,!?;: ") + " " + sentence.text
        merged_words = prev.words + sentence.words
        merged_confidence = (prev.confidence + sentence.confidence) / 2
        return CommittedSentence(
            text=merged_text,
            words=merged_words,
            end_timestamp=sentence.end_timestamp,
            confidence=merged_confidence,
            speech_start=prev.speech_start,
        )

    def _find_temporal_overlaps(
        self, sentence: CommittedSentence,
    ) -> list[tuple[int, float]]:
        overlaps: list[tuple[int, float]] = []
        for i, existing in enumerate(self._history):
            overlap = self._compute_temporal_overlap(
                sentence.speech_start, sentence.end_timestamp,
                existing.speech_start, existing.end_timestamp,
            )
            if overlap > self._overlap_threshold:
                overlaps.append((i, overlap))
        return sorted(overlaps, key=lambda x: -x[1])

    def _compute_temporal_overlap(
        self, s1_start: float, s1_end: float,
        s2_start: float, s2_end: float,
    ) -> float:
        latest_start = max(s1_start, s2_start)
        earliest_end = min(s1_end, s2_end)
        if earliest_end <= latest_start:
            return 0.0
        overlap = earliest_end - latest_start
        duration = min(s1_end - s1_start, s2_end - s2_start)
        if duration <= 0:
            return 0.0
        return overlap / duration

    def _should_replace(
        self, old: CommittedSentence, new: CommittedSentence,
        overlap_ratio: float,
    ) -> bool:
        if new.confidence <= old.confidence + self._confidence_gap:
            return False
        if len(new.text.split()) < len(old.text.split()):
            return False
        return True

    def _needs_retranslation(
        self, old_text: str, new_text: str, old_conf: float, new_conf: float,
    ) -> bool:
        """Check if the text change is significant enough to re-translate."""
        old_words = old_text.strip().lower().split()
        new_words = new_text.strip().lower().split()
        word_diff = abs(len(new_words) - len(old_words))
        conf_gap = new_conf - old_conf
        if word_diff >= self._min_words_for_retranslation:
            return True
        if conf_gap >= self._min_confidence_gap_for_retranslation:
            return True
        if len(new_words) == len(old_words):
            mismatches = sum(1 for a, b in zip(new_words, old_words) if a != b)
            if mismatches >= self._min_words_for_retranslation:
                return True
        return False

    def _trim_history(self) -> bool:
        if len(self._history) > self._max_history:
            self._history.pop(0)
            self._history_ids.pop(len(self._history), None)
            shifted = {}
            for k, v in self._history_ids.items():
                shifted[k - 1] = v
            self._history_ids = shifted
            return True
        return False
