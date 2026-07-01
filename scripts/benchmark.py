import time
from typing import Dict

import numpy as np
import psutil
import torch


class BenchmarkRunner:
    def __init__(self) -> None:
        self.results: Dict[str, float] = {}

    def measure_latency(
        self,
        func,
        *args,
        runs: int = 10,
        **kwargs,
    ) -> float:
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        avg_latency = np.mean(times)
        self.results["avg_latency"] = avg_latency
        return avg_latency

    def measure_rtf(
        self,
        audio_duration: float,
        processing_time: float,
    ) -> float:
        rtf = processing_time / audio_duration
        self.results["rtf"] = rtf
        return rtf

    def measure_resources(self) -> Dict[str, float]:
        process = psutil.Process()

        cpu_percent = process.cpu_percent(interval=1)
        memory_mb = process.memory_info().rss / 1024 / 1024

        gpu_memory = 0.0
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024

        self.results["cpu_percent"] = cpu_percent
        self.results["memory_mb"] = memory_mb
        self.results["gpu_memory_mb"] = gpu_memory

        return {
            "cpu_percent": cpu_percent,
            "memory_mb": memory_mb,
            "gpu_memory_mb": gpu_memory,
        }

    def run_benchmark(
        self,
        pipeline,
        audio_data: bytes,
        iterations: int = 10,
    ) -> Dict[str, float]:
        print(f"Running benchmark with {iterations} iterations...")

        times = []
        for i in range(iterations):
            start = time.perf_counter()
            pipeline.process_audio(audio_data)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            print(f"  Iteration {i+1}: {elapsed:.4f}s")

        self.results["avg_processing_time"] = np.mean(times)
        self.results["min_processing_time"] = np.min(times)
        self.results["max_processing_time"] = np.max(times)
        self.results["std_processing_time"] = np.std(times)

        self.measure_resources()

        print("\nBenchmark Results:")
        for key, value in self.results.items():
            print(f"  {key}: {value:.4f}")

        return self.results
