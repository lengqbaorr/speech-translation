from backend.app.modules.subtitle.manager import SubtitleManager


class TestSubtitleManager:
    def test_init(self):
        mgr = SubtitleManager(max_history=10)
        assert len(mgr.get_all()) == 0

    def test_add_subtitle(self):
        mgr = SubtitleManager()
        entry = mgr.add("Hello", "Xin chào")
        assert entry.original == "Hello"
        assert entry.is_active is True
        assert len(mgr.get_all()) == 1

    def test_deactivation_on_add(self):
        mgr = SubtitleManager()
        mgr.add("First", "Đầu tiên")
        mgr.add("Second", "Thứ hai")
        all_entries = mgr.get_all()
        assert all_entries[0].is_active is False
        assert all_entries[1].is_active is True

    def test_max_history(self):
        mgr = SubtitleManager(max_history=5)
        for i in range(10):
            mgr.add(f"Line {i}", f"Dòng {i}")
        assert len(mgr.get_all()) == 5

    def test_get_display(self):
        mgr = SubtitleManager()
        for i in range(10):
            mgr.add(f"Line {i}", f"Dòng {i}")
        display = mgr.get_display(window_size=3)
        assert len(display) == 3

    def test_event_handler(self):
        mgr = SubtitleManager()
        events = []
        mgr.on_event(lambda e: events.append(e))
        mgr.add("Hello", "Xin chào")
        assert len(events) == 1
        assert events[0].event_type == "added"

    def test_clear(self):
        mgr = SubtitleManager()
        mgr.add("Hello", "Xin chào")
        mgr.clear()
        assert len(mgr.get_all()) == 0
