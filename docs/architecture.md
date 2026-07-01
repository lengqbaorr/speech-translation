# Architecture

## System Overview

The Speech Translation system captures system audio in real-time, processes it through a streaming pipeline, and displays translated subtitles.

## Pipeline Flow

```
┌─────────────┐    ┌─────────┐    ┌─────────┐    ┌────────────┐    ┌──────────────┐
│ Audio       │───▶│   VAD   │───▶│  ASR    │───▶│ Translation│───▶│   Subtitle   │
│ Capture     │    │ (Silero)│    │(Whisper)│    │   (NLLB)   │    │   Formatter  │
└─────────────┘    └─────────┘    └─────────┘    └────────────┘    └──────────────┘
```

## Components

### Backend (FastAPI + WebSocket)

- **API Layer**: REST endpoints and WebSocket handlers
- **Pipeline**: Orchestrates VAD → ASR → Translation flow
- **Modules**: Independent AI modules with abstract interfaces

### Client (Desktop App)

- **Capture**: System audio via WASAPI loopback
- **Network**: WebSocket client for server communication
- **UI**: Subtitle display window

## Design Patterns

- **Strategy Pattern**: Interchangeable ASR/Translation backends
- **Observer Pattern**: Pipeline event callbacks
- **Factory Pattern**: Model instantiation based on config
