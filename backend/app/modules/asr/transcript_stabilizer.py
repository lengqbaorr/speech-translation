import time
from dataclasses import dataclass, field
from typing import Optional

from backend.app.core.logging import get_logger
from backend.app.models.asr_result import ASRResult, CommittedSentence, WordInfo
from backend.app.modules.asr.phrase_completion import PhraseCompletionDetector
from backend.app.modules.asr.sentence_boundary import SentenceBoundaryDetector
from backend.app.modules.asr.transcript_refiner import (
    TranscriptRefiner, RefinementEvent,
)
from backend.app.modules.asr.punctuation_restorer import PunctuationRestorer
from backend.app.modules.asr.stability_detector import (
    StabilityDetector, StabilityInfo,
)

logger = get_logger("transcript_stabilizer")

_MIN_STABLE_WORDS_FOR_COMMIT = 5
_MAX_HYPOTHESIS_WORDS_BEFORE_FORCE = 50
_FORCE_STABLE_DURATION = 5.0


@dataclass
class StabilizationConfig:
    stable_windows: int = 3
    similarity_threshold: float = 0.92
    commit_on_sentence_end: bool = True
    max_tentative_length: int = 300
    tier1_min_prefix_length: int = 20
    tier1_require_identical: bool = True
    confidence_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    min_commit_delay: float = 1.5
    max_tentative_delay: float = 4.0
    min_commit_confidence: float = 0.90
    force_commit_confidence: float = 0.70
    enable_refinement: bool = True
    refine_overlap_threshold: float = 0.3
    refine_confidence_gap: float = 0.05
    context_buffer_size: int = 0
    min_stable_windows: int = 3
    min_stable_duration: float = 2.0
    stability_word_threshold: float = 0.95


@dataclass
class TranscriptState:
    committed_text: str = ""
    committed_words: list[WordInfo] = field(default_factory=list)
    _pending_text: str = ""
    _pending_words: list[WordInfo] = field(default_factory=list)
    _pending_start_time: float = 0.0
    _window_count: int = 0


class TranscriptStabilizer:
    """Stability-first transcript stabilizer for streaming ASR.

    Architecture follows Google Live Transcribe / Deepgram:
    Audio → Ring Buffer → Whisper → Token Alignment → Stability Detector
    → Sentence Boundary → Commit

    Key principle: Do NOT commit based on confidence alone.
    Commit only when the SAME text appears across multiple windows.

    Signals for commit:
    1. Stable prefix unchanged for ≥ min_stable_windows (3)
       AND forms a complete sentence (punctuation + phrase-complete)
       AND has ≥ 5 words
    2. Stable prefix unchanged for ≥ min_stable_duration (2.0s)
       AND ends with punctuation
       AND is phrase-complete
    3. Safety: hypothesis grows beyond max_words (50)
    4. Safety: hypothesis pending for ≥ force_duration (5.0s)
    """

    def __init__(
        self,
        config: Optional[StabilizationConfig] = None,
        phrase_detector: Optional[PhraseCompletionDetector] = None,
        sentence_detector: Optional[SentenceBoundaryDetector] = None,
        refiner: Optional[TranscriptRefiner] = None,
        stability_detector: Optional[StabilityDetector] = None,
    ) -> None:
        self.config = config or StabilizationConfig()
        self._state = TranscriptState()
        self._phrase_detector = phrase_detector or PhraseCompletionDetector()
        self._sentence_detector = sentence_detector or SentenceBoundaryDetector()
        self._refiner = refiner or TranscriptRefiner(
            max_history=5,
            overlap_threshold=self.config.refine_overlap_threshold,
            confidence_gap=self.config.refine_confidence_gap,
            enable_merge=True,
        )
        self._restorer = PunctuationRestorer()
        self._stability = stability_detector or StabilityDetector(
            max_history=10,
            min_stable_windows=self.config.min_stable_windows,
            min_stable_duration=self.config.min_stable_duration,
            stability_word_threshold=self.config.stability_word_threshold,
            word_similarity_threshold=self.config.similarity_threshold,
        )
        self._context_buffer: list[str] = []

    def process_transcript(self, result: ASRResult) -> list[CommittedSentence]:
        if not result.text or not result.text.strip():
            return []

        self._state._window_count += 1
        text = result.text.strip()
        word_texts = [w.word.strip() for w in result.all_words]
        words = result.all_words

        stability = self._stability.add_hypothesis(text, word_texts)

        self._state._pending_text = stability.full_text
        self._state._pending_words = words

        committed: list[CommittedSentence] = []

        if self._should_commit(stability, words):
            sentence = self._commit_stable(stability, words)
            if sentence:
                committed.append(sentence)
                self._state._pending_text = stability.unstable_suffix
                self._state._pending_words = words[len(stability.stable_word_texts):]
                self._stability.reset()

        if self.config.enable_refinement:
            all_refinements: list[RefinementEvent] = []
            for sentence in committed:
                all_refinements.extend(self._refiner.add_committed(sentence))
            for ref in all_refinements:
                logger.info(
                    "Refinement: '%.40s' -> '%.40s' (conf %.2f -> %.2f)",
                    ref.old_sentence.text, ref.new_sentence.text,
                    ref.old_sentence.confidence, ref.new_sentence.confidence,
                )
                self._update_committed_refinement(ref)

        return committed

    def flush(self) -> list[CommittedSentence]:
        """Flush pending text.

        Note: VAD silence does NOT trigger flush in normal operation.
        This is only called when:
        - Session ends (WebSocket disconnect)
        - Very long silence (≥5s) detected upstream
        """
        committed: list[CommittedSentence] = []
        if self._state._pending_text and self._state._pending_text.strip():
            confidence = self._compute_confidence(self._state._pending_words)
            restored = self._restorer.restore(self._state._pending_text)
            if restored:
                sentence = CommittedSentence(
                    text=restored,
                    words=self._state._pending_words,
                    end_timestamp=self._state._pending_words[-1].end if self._state._pending_words else 0.0,
                    confidence=confidence,
                    speech_start=self._state._pending_words[0].start if self._state._pending_words else 0.0,
                )
                committed.append(sentence)
                self._update_committed_state(restored, self._state._pending_words)
                logger.info("Flush committed: %s", restored[:80])
        self._stability.reset()
        self._state._pending_text = ""
        self._state._pending_words = []
        return committed

    def _should_commit(self, stability: StabilityInfo, words: list[WordInfo]) -> bool:
        if not stability.stable_prefix:
            return False

        stable_words = stability.stable_word_texts
        if len(stable_words) < _MIN_STABLE_WORDS_FOR_COMMIT:
            logger.debug("Defer: only %d stable words (< %d)", len(stable_words), _MIN_STABLE_WORDS_FOR_COMMIT)
            return False

        stable_text = stability.stable_prefix
        elapsed = stability.stable_duration

        if not stability.is_stable:
            logger.debug(
                "Defer: not stable (count=%d, dur=%.1fs)",
                stability.stable_count, elapsed,
            )
            return False

        if self.config.commit_on_sentence_end:
            if not self._sentence_detector.is_sentence_boundary(stable_text):
                logger.debug("Defer: stable but no sentence boundary: '%s'", stable_text[-40:])
                if elapsed >= _FORCE_STABLE_DURATION:
                    logger.debug("Force commit: stable for %.1fs", elapsed)
                    return True
                return False

            if not self._phrase_detector.is_complete(stable_text):
                logger.debug("Defer: stable and boundary but incomplete phrase: '%s'", stable_text[-30:])
                if elapsed >= _FORCE_STABLE_DURATION:
                    return True
                return False

            logger.debug(
                "Commit: stable count=%d dur=%.1fs text='%s'",
                stability.stable_count, elapsed, stable_text[:60],
            )
            return True

        if len(stable_words) >= _MAX_HYPOTHESIS_WORDS_BEFORE_FORCE:
            logger.debug("Commit: max stable words reached (%d)", len(stable_words))
            return True

        if elapsed >= _FORCE_STABLE_DURATION:
            logger.debug("Commit: force duration (%.1fs)", elapsed)
            return True

        return False

    def _commit_stable(
        self, stability: StabilityInfo, current_words: list[WordInfo],
    ) -> Optional[CommittedSentence]:
        if not stability.stable_word_texts:
            return None

        stable_text = self._restorer.restore(stability.stable_prefix)
        if not stable_text:
            return None

        stable_end_idx = len(stability.stable_word_texts)
        stable_words_obj = current_words[:stable_end_idx]
        confidence = self._compute_confidence(stable_words_obj)
        end_ts = stable_words_obj[-1].end if stable_words_obj else 0.0
        speech_start = stable_words_obj[0].start if stable_words_obj else 0.0

        sentence = CommittedSentence(
            text=stable_text,
            words=stable_words_obj,
            end_timestamp=end_ts,
            confidence=confidence,
            speech_start=speech_start,
        )

        self._update_committed_state(stable_text, stable_words_obj)

        logger.info(
            "Committed (%.0f%% conf, %d words, ts=%.1f-%.1f): %s",
            confidence * 100, len(stable_words_obj), speech_start, end_ts, stable_text[:80],
        )

        return sentence

    def _update_committed_state(self, text: str, words: list[WordInfo]) -> None:
        self._state.committed_text = (
            (self._state.committed_text + " " + text).strip()
            if self._state.committed_text
            else text
        )
        self._state.committed_words.extend(words)
        self._context_buffer.append(text)
        if len(self._context_buffer) > self.config.context_buffer_size:
            self._context_buffer.pop(0)

    def get_committed_text(self) -> str:
        return self._state.committed_text

    def get_tentative_text(self) -> str:
        return self._state._pending_text

    def get_asr_context(self) -> str:
        return self._state.committed_text[-200:] if self._state.committed_text else ""

    def get_translation_context(self) -> str:
        return self._refiner.get_context(max_chars=500)

    def get_context_buffer(self) -> list[str]:
        return list(self._context_buffer)

    def reset(self) -> None:
        self._state = TranscriptState()
        self._refiner.reset()
        self._stability.reset()
        self._context_buffer.clear()

    def _compute_confidence(self, words: list[WordInfo]) -> float:
        if not words:
            return 0.0
        probs = sorted(w.probability for w in words)
        mid = len(probs) // 2
        if len(probs) % 2 == 0 and mid > 0:
            return (probs[mid - 1] + probs[mid]) / 2
        return probs[mid]

    def _update_committed_refinement(self, ref: RefinementEvent) -> None:
        old_text = ref.old_sentence.text
        new_text = ref.new_sentence.text
        if old_text in self._state.committed_text:
            self._state.committed_text = self._state.committed_text.replace(old_text, new_text, 1)
