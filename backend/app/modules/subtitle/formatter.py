from enum import Enum
from typing import Optional

from backend.app.core.logging import get_logger
from backend.app.models.translation import TranslationResult

logger = get_logger("subtitle")


class SubtitleFormat(str, Enum):
    SRT = "srt"
    WEBVTT = "vtt"
    JSON = "json"


class SubtitleFormatter:
    def __init__(self, format: SubtitleFormat = SubtitleFormat.JSON) -> None:
        self.format = format
        self._counter = 0

    def format_result(
        self,
        result: TranslationResult,
    ) -> str:
        if self.format == SubtitleFormat.SRT:
            return self._to_srt(result)
        elif self.format == SubtitleFormat.WEBVTT:
            return self._to_webvtt(result)
        else:
            return self._to_json(result)

    def reset(self) -> None:
        self._counter = 0

    def _to_srt(self, result: TranslationResult) -> str:
        self._counter += 1
        start = self._format_srt_time(result.start_time)
        end = self._format_srt_time(result.end_time)

        return (
            f"{self._counter}\n"
            f"{start} --> {end}\n"
            f"{result.translated_text}\n"
        )

    def _to_webvtt(self, result: TranslationResult) -> str:
        start = self._format_vtt_time(result.start_time)
        end = self._format_vtt_time(result.end_time)

        return f"{start} --> {end}\n{result.translated_text}\n"

    def _to_json(self, result: TranslationResult) -> str:
        import json

        return json.dumps(
            {
                "original": result.original_text,
                "translated": result.translated_text,
                "source_lang": result.source_lang,
                "target_lang": result.target_lang,
                "start_time": result.start_time,
                "end_time": result.end_time,
            },
            ensure_ascii=False,
        )

    def _format_srt_time(self, seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = round((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    def _format_vtt_time(self, seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = round((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
