# Benchmarks

## Metrics

| Metric | Description |
|--------|-------------|
| **Latency** | Time from audio input to subtitle output |
| **RTF** | Real-Time Factor (processing_time / audio_duration) |
| **CPU Usage** | Average CPU utilization during processing |
| **Memory** | RAM usage during processing |
| **GPU Memory** | VRAM usage (if CUDA available) |

## Expected Results

### Hardware Requirements

- **Minimum**: 8GB RAM, 4-core CPU
- **Recommended**: 16GB RAM, NVIDIA GPU with 4GB+ VRAM

### Performance Targets

| Configuration | RTF | Latency |
|---------------|-----|---------|
| GPU (RTX 3060) | < 0.3 | < 2s |
| CPU only | < 1.0 | < 5s |

## Running Benchmarks

```bash
python scripts/benchmark.py
```
