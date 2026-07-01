from backend.app.metrics.collector import SessionMetrics


class TestSessionMetrics:
    def test_init(self):
        m = SessionMetrics(session_id="test123")
        assert m.session_id == "test123"
        assert m.segments_processed == 0
        assert m.rtf == 0.0

    def test_record_latency(self):
        m = SessionMetrics()
        m.record_latency("asr", 100.0)
        m.record_latency("asr", 200.0)
        summary = m.get_summary()
        assert "asr" in summary
        assert summary["asr"]["count"] == 2

    def test_increment_counter(self):
        m = SessionMetrics()
        m.increment_counter("errors")
        m.increment_counter("errors")
        summary = m.get_summary()
        assert summary["counters"]["errors"] == 2

    def test_set_gauge(self):
        m = SessionMetrics()
        m.set_gauge("queue_depth", 5.0)
        summary = m.get_summary()
        assert summary["gauges"]["queue_depth"] == 5.0

    def test_rtf(self):
        m = SessionMetrics()
        m.total_audio_seconds = 10.0
        m.total_processing_seconds = 8.0
        assert m.rtf == 0.8

    def test_reset(self):
        m = SessionMetrics()
        m.record_latency("asr", 100.0)
        m.segments_processed = 5
        m.reset()
        assert m.segments_processed == 0
        summary = m.get_summary()
        assert "asr" not in summary
