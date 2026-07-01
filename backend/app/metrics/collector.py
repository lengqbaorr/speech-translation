import time
from dataclasses import dataclass, field


@dataclass
class SessionMetrics:
    session_id: str = ""
    total_audio_seconds: float = 0.0
    total_processing_seconds: float = 0.0
    segments_processed: int = 0
    segments_dropped: int = 0
    frames_dropped: int = 0
    _latencies: dict[str, list[float]] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)
    _gauges: dict[str, float] = field(default_factory=dict)
    _start_time: float = field(default_factory=time.time)

    def record_latency(self, stage: str, latency_ms: float) -> None:
        if stage not in self._latencies:
            self._latencies[stage] = []
        self._latencies[stage].append(latency_ms)
        if len(self._latencies[stage]) > 500:
            self._latencies[stage] = self._latencies[stage][-500:]

    def increment_counter(self, name: str, value: int = 1) -> None:
        self._counters[name] = self._counters.get(name, 0) + value

    def set_gauge(self, name: str, value: float) -> None:
        self._gauges[name] = value

    @property
    def rtf(self) -> float:
        if self.total_audio_seconds <= 0:
            return 0.0
        return self.total_processing_seconds / self.total_audio_seconds

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._start_time

    def get_summary(self) -> dict:
        summary: dict = {}
        for key, values in self._latencies.items():
            if values:
                sorted_vals = sorted(values)
                n = len(sorted_vals)
                summary[key] = {
                    "p50": sorted_vals[n // 2],
                    "p95": sorted_vals[int(n * 0.95)],
                    "mean": sum(sorted_vals) / n,
                    "count": n,
                }
        summary["counters"] = self._counters.copy()
        summary["gauges"] = self._gauges.copy()
        summary["rtf"] = round(self.rtf, 3)
        summary["uptime_s"] = round(self.uptime_seconds, 1)
        summary["segments"] = self.segments_processed
        summary["audio_s"] = round(self.total_audio_seconds, 1)
        return summary

    def reset(self) -> None:
        self._latencies.clear()
        self._counters.clear()
        self._gauges.clear()
        self.total_audio_seconds = 0.0
        self.total_processing_seconds = 0.0
        self.segments_processed = 0
        self.segments_dropped = 0
        self.frames_dropped = 0
        self._start_time = time.time()
