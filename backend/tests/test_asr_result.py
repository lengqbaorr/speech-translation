import pytest

from backend.app.models.asr_result import ASRResult, SegmentInfo, WordInfo, CommittedSentence


class TestWordInfo:
    def test_create(self):
        w = WordInfo(word=" Hello", start=0.0, end=0.5, probability=0.95)
        assert w.word == " Hello"
        assert w.start == 0.0
        assert w.end == 0.5
        assert w.probability == 0.95


class TestSegmentInfo:
    def test_create(self):
        seg = SegmentInfo(
            text="Hello world",
            start=0.0,
            end=2.0,
            avg_logprob=-0.5,
            no_speech_prob=0.01,
            compression_ratio=1.5,
            words=[
                WordInfo(" Hello", 0.0, 0.5, 0.95),
                WordInfo(" world", 0.5, 1.0, 0.92),
            ],
        )
        assert seg.text == "Hello world"
        assert len(seg.words) == 2


class TestASRResult:
    def test_create_empty(self):
        result = ASRResult(text="")
        assert result.text == ""
        assert result.segments == []
        assert result.all_words == []
        assert result.median_word_probability == 0.0

    def test_all_words(self):
        result = ASRResult(
            text="Hello world",
            segments=[
                SegmentInfo(
                    text="Hello",
                    start=0.0,
                    end=0.5,
                    avg_logprob=-0.4,
                    no_speech_prob=0.01,
                    compression_ratio=1.2,
                    words=[WordInfo(" Hello", 0.0, 0.5, 0.95)],
                ),
                SegmentInfo(
                    text="world",
                    start=0.5,
                    end=1.0,
                    avg_logprob=-0.6,
                    no_speech_prob=0.02,
                    compression_ratio=1.3,
                    words=[WordInfo(" world", 0.5, 1.0, 0.92)],
                ),
            ],
        )
        assert len(result.all_words) == 2

    def test_median_word_probability(self):
        result = ASRResult(
            text="a b c d e",
            segments=[
                SegmentInfo(
                    text="a b c d e",
                    start=0.0,
                    end=1.0,
                    avg_logprob=-0.5,
                    no_speech_prob=0.01,
                    compression_ratio=1.2,
                    words=[
                        WordInfo("a", 0.0, 0.2, 0.8),
                        WordInfo("b", 0.2, 0.4, 0.9),
                        WordInfo("c", 0.4, 0.6, 0.95),
                        WordInfo("d", 0.6, 0.8, 0.7),
                        WordInfo("e", 0.8, 1.0, 0.6),
                    ],
                ),
            ],
        )
        assert result.median_word_probability == 0.8

    def test_avg_logprob(self):
        result = ASRResult(
            text="test",
            segments=[
                SegmentInfo("a", 0, 1, -0.3, 0.01, 1.2, []),
                SegmentInfo("b", 1, 2, -0.7, 0.02, 1.3, []),
            ],
        )
        assert result.avg_logprob == pytest.approx(-0.5)

    def test_max_compression_ratio(self):
        result = ASRResult(
            text="test",
            segments=[
                SegmentInfo("a", 0, 1, -0.3, 0.01, 1.2, []),
                SegmentInfo("b", 1, 2, -0.7, 0.02, 2.8, []),
            ],
        )
        assert result.max_compression_ratio == 2.8

    def test_max_no_speech_prob(self):
        result = ASRResult(
            text="test",
            segments=[
                SegmentInfo("a", 0, 1, -0.3, 0.05, 1.2, []),
                SegmentInfo("b", 1, 2, -0.7, 0.8, 1.3, []),
            ],
        )
        assert result.max_no_speech_prob == 0.8


class TestCommittedSentence:
    def test_create(self):
        cs = CommittedSentence(
            text="Hello world",
            words=[
                WordInfo(" Hello", 0.0, 0.5, 0.95),
                WordInfo(" world", 0.5, 1.0, 0.92),
            ],
            end_timestamp=1.0,
            confidence=0.935,
            speech_start=0.0,
        )
        assert cs.text == "Hello world"
        assert cs.end_timestamp == 1.0
        assert cs.confidence == 0.935
        assert cs.speech_start == 0.0
        assert len(cs.words) == 2

    def test_defaults(self):
        cs = CommittedSentence(text="test")
        assert cs.words == []
        assert cs.end_timestamp == 0.0
        assert cs.confidence == 0.0
        assert cs.speech_start == 0.0
