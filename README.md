# Real-time Speech Translation

Hệ thống dịch speech real-time trên Windows, chuyển đổi System Audio → Text → Dịch tự động → Hiển thị phụ đề.

## Motivation

Project thể hiện khả năng thiết kế và triển khai hệ thống AI hoàn chỉnh, tập trung vào:

- **AI Engineering**: Tích hợp nhiều mô hình AI (VAD, ASR, Translation)
- **Speech AI**: Xử lý audio real-time với streaming pipeline
- **NLP**: Machine Translation với NLLB-200
- **Software Engineering**: Clean Architecture, modular design

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    SYSTEM ARCHITECTURE                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐                                               │
│  │  Windows PC  │                                               │
│  │  (Client)    │                                               │
│  └──────┬───────┘                                               │
│         │                                                        │
│         │  1. Capture System Audio (WASAPI Loopback)            │
│         ▼                                                        │
│  ┌──────────────┐     WebSocket      ┌──────────────────────┐  │
│  │ audio_capture │ ──────────────────▶│    FastAPI Backend   │  │
│  └──────────────┘   (raw PCM bytes)  │    (Docker)          │  │
│                                       │                      │  │
│                                       │  ┌────────────────┐  │  │
│                                       │  │  VAD (Silero)  │  │  │
│                                       │  └───────┬────────┘  │  │
│                                       │          ▼           │  │
│                                       │  ┌────────────────┐  │  │
│                                       │  │ ASR (Whisper)  │  │  │
│                                       │  └───────┬────────┘  │  │
│                                       │          ▼           │  │
│                                       │  ┌────────────────┐  │  │
│                                       │  │Translation(NLLB)│  │  │
│                                       │  └───────┬────────┘  │  │
│                                       │          ▼           │  │
│                                       │  ┌────────────────┐  │  │
│                                       │  │Subtitle Format │  │  │
│                                       │  └───────┬────────┘  │  │
│                                       └──────────┼───────────┘  │
│                                                  ▼              │
│                                       WebSocket Response       │
│                                                  ▼              │
│                                       ┌────────────────┐       │
│                                       │   UI Display   │       │
│                                       └────────────────┘       │
└─────────────────────────────────────────────────────────────────┘
```

## Folder Structure

```
speech-translation/
├── backend/                    # AI Engine (Docker)
│   ├── app/
│   │   ├── api/               # HTTP routes + WebSocket handlers
│   │   ├── core/              # Config, logging, exceptions
│   │   ├── interfaces/        # Abstract Base Classes (ABC)
│   │   ├── models/            # Pydantic schemas
│   │   └── modules/
│   │       ├── vad/           # Silero VAD
│   │       ├── audio_processor/  # Chunking logic
│   │       ├── asr/           # Faster-Whisper
│   │       ├── translation/   # NLLB-200
│   │       ├── subtitle/      # SRT/WebVTT/JSON formatter
│   │       └── pipeline/      # Streaming pipeline
│   ├── configs/               # YAML configuration
│   └── tests/                 # Unit tests (pytest)
├── client/                    # Desktop App (native)
│   ├── capture/               # WASAPI loopback
│   ├── network/               # WebSocket client
│   └── ui/                    # CustomTkinter UI
├── scripts/                   # DevOps utilities
├── docs/                      # Documentation
├── pyproject.toml             # Package configuration
├── docker-compose.yml
└── .env.example
```

## Installation

### Docker (Recommended)

```bash
# Clone repository
git clone https://github.com/yourusername/speech-translation.git
cd speech-translation

# Create .env file
cp .env.example .env

# Build and run
docker compose up --build
```

### Local Development

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install package
pip install -e ".[client,dev]"

# Download models
python scripts/download_models.py

# Check GPU
python scripts/setup_gpu.py
```

## Usage

### Start Backend

```bash
uvicorn backend.app.main:app --reload --port 8000
```

### Start Client (new terminal)

```bash
python -m client.main
```

### Run Tests

```bash
pytest backend/tests/ -v
```

## Configuration

Edit `backend/configs/default.yaml`:

```yaml
asr:
  model_size: "large-v3"
  device: "cuda"

translation:
  model_name: "facebook/nllb-200-distilled-600M"
  source_lang: "eng"
  target_lang: "vie"
```

Environment variables (`.env`):

```bash
ST_SERVER_PORT=8000
ST_ASR_DEVICE=cuda
ST_TRANSLATION_DEVICE=cuda
```

## Benchmark

```bash
python scripts/benchmark.py
```

Measures:
- **Latency**: Audio input → subtitle output
- **RTF**: Real-Time Factor (< 1.0 = real-time)
- **CPU/RAM Usage**

## Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | FastAPI, WebSocket, asyncio |
| ASR | Faster-Whisper (Whisper large-v3) |
| VAD | Silero VAD |
| Translation | NLLB-200 (600M params) |
| Client | CustomTkinter, SoundCard |
| Container | Docker, Docker Compose |
| Config | YAML, Pydantic Settings |

## Future Work

- [ ] Multi-language support
- [ ] Speaker diarization
- [ ] Subtitle export (SRT/WebVTT)
- [ ] GPU optimization
- [ ] Browser extension
- [ ] Mobile app

## License

MIT
