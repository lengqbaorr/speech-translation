import pytest

from backend.app.models.transcript import Transcript
from backend.app.models.translation import TranslationResult


class TestTranscript:
    def test_create(self):
        t = Transcript(text="Hello world")
        assert t.text == "Hello world"
        assert t.confidence == 0.0


class TestTranslationResult:
    def test_create(self):
        r = TranslationResult(
            original_text="Hello",
            translated_text="Xin chao",
        )
        assert r.original_text == "Hello"
        assert r.translated_text == "Xin chao"
        assert r.source_lang == "eng"
        assert r.target_lang == "vie"
