from backend.app.modules.pipeline.session import StreamingSession


class TestStreamingSession:
    def test_init(self):
        s = StreamingSession(sample_rate=16000)
        assert len(s.session_id) == 12
        assert s.last_transcript == ""

    def test_add_transcript(self):
        s = StreamingSession()
        entry = s.add_transcript("Hello world", duration=2.0)
        assert entry.text == "Hello world"
        assert s.last_transcript == "Hello world"
        assert len(s.transcript_history) == 1

    def test_add_translation(self):
        s = StreamingSession()
        entry = s.add_translation("Hello", "Xin chào")
        assert entry.original == "Hello"
        assert entry.translated == "Xin chào"

    def test_add_subtitle(self):
        s = StreamingSession()
        entry = s.add_subtitle("Hello", "Xin chào")
        assert entry.original == "Hello"
        assert entry.is_active is True
        assert len(s.subtitle_history) == 1

    def test_add_subtitle_with_timestamps(self):
        s = StreamingSession()
        entry = s.add_subtitle(
            "Hello", "Xin chào",
            speech_start=100.0, speech_end=102.0,
        )
        assert entry.start_time == 100.0
        assert entry.end_time == 102.0

    def test_subtitle_deactivation(self):
        s = StreamingSession()
        s.add_subtitle("First", "Đầu tiên")
        s.add_subtitle("Second", "Thứ hai")
        assert s.subtitle_history[0].is_active is False
        assert s.subtitle_history[1].is_active is True

    def test_get_asr_context(self):
        s = StreamingSession()
        s.add_transcript("Hello world")
        s.add_transcript("How are you")
        ctx = s.get_asr_context()
        assert "Hello world" in ctx
        assert "How are you" in ctx

    def test_get_display_window(self):
        s = StreamingSession()
        for i in range(15):
            s.add_subtitle(f"Line {i}", f"Dòng {i}")
        window = s.get_display_window(window_size=5)
        assert len(window) == 5

    def test_reset(self):
        s = StreamingSession()
        s.add_transcript("test")
        s.add_translation("a", "b")
        s.add_subtitle("a", "b")
        s.reset()
        assert len(s.transcript_history) == 0
        assert len(s.translation_history) == 0
        assert len(s.subtitle_history) == 0
