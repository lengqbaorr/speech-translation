import time
import numpy as np

from backend.app.modules.asr.streaming_asr import StreamingASR
from backend.app.modules.asr.transcript_stabilizer import StabilizationConfig
from backend.app.models.asr_result import ASRResult, SegmentInfo, WordInfo


def make_result(
    text: str,
    words: list[WordInfo] | None = None,
    avg_logprob: float = -0.5,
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
                text=text, start=0.0, end=len(words) * 0.5,
                avg_logprob=avg_logprob, no_speech_prob=0.01,
                compression_ratio=1.5, words=words,
            )
        ],
    )


def commit_after_n_calls(sa: StreamingASR, text: str, n: int = 4) -> list:
    result = make_result(text)
    for _ in range(n - 1):
        sa.process_transcript(result)
    return sa.process_transcript(result)


class TestStreamingASR:
    def test_init(self):
        sa = StreamingASR(sample_rate=16000, window_duration=5.0, step_duration=0.5)
        assert sa.sample_rate == 16000
        assert sa.window_duration == 5.0
        assert sa.step_duration == 0.5

    def test_add_frame(self):
        sa = StreamingASR(sample_rate=16000)
        frame = np.zeros(4000, dtype=np.float32)
        sa.add_frame(frame)
        assert len(sa._audio_buffer) == 1

    def test_should_run_asr_initial(self):
        sa = StreamingASR(sample_rate=16000, step_duration=0.5)
        assert sa.should_run_asr() is True

    def test_should_run_asr_cooldown(self):
        sa = StreamingASR(sample_rate=16000, step_duration=1.0)
        sa._last_asr_time = time.time()
        assert sa.should_run_asr() is False

    def test_process_transcript_returns_committed(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        sa = StreamingASR(stabilization_config=config)
        result = make_result("The quick brown fox jumps.")
        committed = commit_after_n_calls(sa, "The quick brown fox jumps.", n=4)
        assert len(committed) == 1
        assert committed[0].text == "The quick brown fox jumps."

    def test_process_transcript_returns_committed_after_2s(self):
        config = StabilizationConfig(min_stable_windows=5, min_stable_duration=0.0)
        sa = StreamingASR(stabilization_config=config)
        result = make_result("The quick brown fox jumps.")
        committed = commit_after_n_calls(sa, "The quick brown fox jumps.", n=3)
        assert len(committed) == 1

    def test_process_transcript_no_sentence(self):
        sa = StreamingASR()
        result = make_result("The quick brown fox jumped")
        for _ in range(4):
            committed = sa.process_transcript(result)
        assert committed == []

    def test_flush_pending(self):
        sa = StreamingASR()
        sa.process_transcript(make_result("Some unfinished text"))
        committed = sa.flush_pending()
        assert len(committed) > 0

    def test_flush_pending_empty(self):
        sa = StreamingASR()
        committed = sa.flush_pending()
        assert committed == []

    def test_get_asr_context(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        sa = StreamingASR(stabilization_config=config)
        commit_after_n_calls(sa, "They know everyone in the world.", n=4)
        ctx = sa.get_asr_context()
        assert "They know" in ctx

    def test_get_window_audio(self):
        sa = StreamingASR(sample_rate=16000)
        for _ in range(5):
            sa.add_frame(np.ones(4000, dtype=np.float32))
        result = sa.get_window_audio()
        assert result is not None
        assert len(result) == 20000

    def test_get_window_audio_empty(self):
        sa = StreamingASR()
        assert sa.get_window_audio() is None

    def test_get_window_audio_too_short(self):
        sa = StreamingASR(sample_rate=16000)
        sa.add_frame(np.zeros(8000, dtype=np.float32))
        assert sa.get_window_audio() is None

    def test_trim_buffer_after_commit(self):
        sa = StreamingASR(sample_rate=16000, window_duration=1.0)
        for _ in range(10):
            sa.add_frame(np.zeros(4000, dtype=np.float32))
        sa._trim_buffer_after_commit(1.0)
        assert sum(len(f) for f in sa._audio_buffer) < 10 * 4000

    def test_get_window_start_offset(self):
        sa = StreamingASR(sample_rate=16000)
        assert sa.get_window_start_offset() == 0.0

    def test_reset(self):
        sa = StreamingASR()
        sa.add_frame(np.zeros(4000, dtype=np.float32))
        sa.process_transcript(make_result("Hello world."))
        sa.reset()
        assert len(sa._audio_buffer) == 0
        assert sa.get_committed_text() == ""

    def test_stabilization_config_passed(self):
        config = StabilizationConfig(stable_windows=3, min_stable_windows=3)
        sa = StreamingASR(stabilization_config=config)
        assert sa.stabilizer.config.stable_windows == 3
        assert sa.stabilizer.config.min_stable_windows == 3

    def test_confidence_in_committed(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        sa = StreamingASR(stabilization_config=config)
        words = [
            WordInfo("The", 0.0, 0.3, 0.95),
            WordInfo(" quick", 0.3, 0.5, 0.92),
            WordInfo(" brown", 0.5, 0.7, 0.94),
            WordInfo(" fox", 0.7, 0.9, 0.93),
            WordInfo(" jumps.", 0.9, 1.2, 0.91),
        ]
        result = make_result("The quick brown fox jumps.", words=words)
        committed = []
        for _ in range(4):
            c = sa.process_transcript(result)
            if c:
                committed = c
        assert len(committed) == 1
        assert committed[0].confidence > 0.9

    def test_stability_requires_multiple_windows(self):
        config = StabilizationConfig(min_stable_windows=3, min_stable_duration=10.0)
        sa = StreamingASR(stabilization_config=config)
        committed = sa.process_transcript(make_result("The quick brown fox jumps."))
        assert committed == []
