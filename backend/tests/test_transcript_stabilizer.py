import pytest

from backend.app.modules.asr.transcript_stabilizer import (
    TranscriptStabilizer,
    StabilizationConfig,
)
from backend.app.models.asr_result import ASRResult, SegmentInfo, WordInfo


def make_result(
    text: str,
    words: list[WordInfo] | None = None,
    avg_logprob: float = -0.5,
    compression_ratio: float = 1.5,
    no_speech_prob: float = 0.01,
) -> ASRResult:
    if words is None:
        words = []
        for i, w in enumerate(text.split()):
            words.append(WordInfo(
                word=f" {w}" if i > 0 else w,
                start=i * 0.5,
                end=(i + 1) * 0.5,
                probability=0.9,
            ))
    return ASRResult(
        text=text,
        segments=[
            SegmentInfo(
                text=text,
                start=0.0,
                end=len(words) * 0.5,
                avg_logprob=avg_logprob,
                no_speech_prob=no_speech_prob,
                compression_ratio=compression_ratio,
                words=words,
            )
        ],
    )


def stable_commit(stab: TranscriptStabilizer, text: str, n: int = 4):
    result = make_result(text)
    for _ in range(n - 1):
        stab.process_transcript(result)
    return stab.process_transcript(result)


class TestStabilizationConfig:
    def test_defaults(self):
        config = StabilizationConfig()
        assert config.stable_windows == 3
        assert config.min_stable_windows == 3
        assert config.min_stable_duration == 2.0
        assert config.stability_word_threshold == 0.95
        assert config.similarity_threshold == 0.92
        assert config.commit_on_sentence_end is True
        assert config.tier1_min_prefix_length == 20
        assert config.min_commit_delay == 1.5

    def test_custom(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=5.0)
        assert config.min_stable_windows == 3
        assert config.min_stable_duration == 5.0


class TestTranscriptStabilizer:
    def test_init(self):
        stab = TranscriptStabilizer()
        assert stab.get_tentative_text() == ""
        assert stab.get_committed_text() == ""

    def test_first_transcript_goes_to_tentative(self):
        stab = TranscriptStabilizer()
        result = make_result("Government agencies")
        committed = stab.process_transcript(result)
        assert committed == []
        assert stab.get_tentative_text() == "Government agencies"

    def test_sentence_end_commits_after_stable(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        committed = stable_commit(stab, "The quick brown fox jumps.", n=4)
        assert len(committed) == 1
        assert committed[0].text == "The quick brown fox jumps."

    def test_question_mark_commits_after_stable(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        committed = stable_commit(stab, "How are you doing today?", n=4)
        assert len(committed) == 1

    def test_exclamation_mark_commits_after_stable(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        committed = stable_commit(stab, "We all had a great time!", n=4)
        assert len(committed) == 1

    def test_sentence_boundary_min_words_rejected(self):
        stab = TranscriptStabilizer()
        result = make_result("Hello world.")
        committed = stab.process_transcript(result)
        assert committed == []
        assert stab.get_tentative_text() == "Hello world."

    def test_incomplete_phrase_deferred(self):
        stab = TranscriptStabilizer()
        result = make_result("Bronze and")
        committed = stab.process_transcript(result)
        assert committed == []

    def test_single_window_does_not_commit(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        committed = stab.process_transcript(make_result("The quick brown fox jumps."))
        assert committed == []

    def test_two_windows_do_not_commit(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        result = make_result("The quick brown fox jumps.")
        stab.process_transcript(result)
        committed = stab.process_transcript(result)
        assert committed == []

    def test_flush_on_speech_end(self):
        stab = TranscriptStabilizer()
        stab.process_transcript(make_result("Hello world"))
        committed = stab.flush()
        assert len(committed) > 0
        assert "Hello world" in committed[0].text

    def test_flush_empty(self):
        stab = TranscriptStabilizer()
        committed = stab.flush()
        assert committed == []

    def test_empty_transcript_ignored(self):
        stab = TranscriptStabilizer()
        committed = stab.process_transcript(make_result(""))
        assert committed == []

    def test_confidence_preserved(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        words = [
            WordInfo("The", 0.0, 0.3, 0.95),
            WordInfo(" quick", 0.3, 0.6, 0.92),
            WordInfo(" brown", 0.6, 0.9, 0.94),
            WordInfo(" fox", 0.9, 1.2, 0.93),
            WordInfo(" jumped.", 1.2, 1.5, 0.91),
        ]
        result = make_result("The quick brown fox jumped.", words=words)
        committed = []
        for _ in range(4):
            c = stab.process_transcript(result)
            if c:
                committed = c
        assert len(committed) == 1
        assert committed[0].confidence == pytest.approx(0.93, abs=0.02)

    def test_word_timestamps_preserved(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        words = [
            WordInfo("The", 0.0, 0.3, 0.95),
            WordInfo(" quick", 0.3, 0.6, 0.92),
            WordInfo(" brown", 0.6, 0.9, 0.94),
            WordInfo(" fox", 0.9, 1.2, 0.93),
            WordInfo(" jumped.", 1.2, 1.5, 0.91),
        ]
        result = make_result("The quick brown fox jumped.", words=words)
        committed = []
        for _ in range(4):
            c = stab.process_transcript(result)
            if c:
                committed = c
        assert len(committed) == 1
        assert committed[0].end_timestamp == 1.5
        assert committed[0].speech_start == 0.0

    def test_get_asr_context(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        stable_commit(stab, "They know everyone in the world.", n=4)
        ctx = stab.get_asr_context()
        assert "They know" in ctx

    def test_get_translation_context(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        stable_commit(stab, "They know everyone in the world.", n=4)
        ctx = stab.get_translation_context()
        assert "They know" in ctx

    def test_reset(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        stable_commit(stab, "They know everyone in the world.", n=4)
        stab.reset()
        assert stab.get_committed_text() == ""
        assert stab.get_tentative_text() == ""

    def test_max_tentative_length_config(self):
        config = StabilizationConfig(max_tentative_length=20)
        assert config.max_tentative_length == 20

    def test_incremental_text(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        stable_commit(stab, "We see our first example here.", n=4)
        committed = stable_commit(stab, "We see our first example here. And we see our second example done.", n=4)
        assert len(committed) >= 1
        assert "second example done" in committed[0].text

    def test_incremental_text_sentence_complete(self):
        """Second sentence with punctuation commits properly."""
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        stable_commit(stab, "We see our first example here.", n=4)
        committed = stable_commit(stab, "We see our second example done too.", n=4)
        assert len(committed) == 1

    def test_multiple_sentences(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        c1 = stable_commit(stab, "We see our first sentence here.", n=4)
        assert len(c1) == 1
        c2 = stable_commit(stab, "We see our second sentence here.", n=4)
        assert len(c2) == 1

    def test_get_incremental_update(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        stable_commit(stab, "They know everyone in the world.", n=4)
        committed = stab.get_committed_text()
        assert "They know everyone" in committed

        stable_commit(stab, "They know everyone in the world. How are you doing today?", n=4)
        committed = stab.get_committed_text()
        assert "How are you doing today" in committed

    def test_get_incremental_update_third_sentence(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        stab = TranscriptStabilizer(config)
        stable_commit(stab, "We see our first sentence here.", n=4)
        stable_commit(stab, "We see our first sentence here. This is the second sentence.", n=4)
        committed = stab.get_committed_text()
        assert "first sentence" in committed
