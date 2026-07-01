from backend.app.modules.subtitle.formatter import SubtitleFormatter, SubtitleFormat
from backend.app.models.translation import TranslationResult


class TestSubtitleFormatter:
    def test_json_format(self):
        formatter = SubtitleFormatter(SubtitleFormat.JSON)
        result = TranslationResult(
            original_text="Hello",
            translated_text="Xin chao",
            start_time=1.5,
            end_time=3.2,
        )

        output = formatter.format_result(result)
        assert "Hello" in output
        assert "Xin chao" in output

    def test_srt_format(self):
        formatter = SubtitleFormatter(SubtitleFormat.SRT)
        result = TranslationResult(
            original_text="Hello",
            translated_text="Xin chao",
            start_time=3661.5,
            end_time=3663.2,
        )

        output = formatter.format_result(result)
        assert "01:01:01,500" in output
        assert "01:01:03,200" in output

    def test_reset(self):
        formatter = SubtitleFormatter(SubtitleFormat.SRT)
        formatter._counter = 5
        formatter.reset()
        assert formatter._counter == 0
