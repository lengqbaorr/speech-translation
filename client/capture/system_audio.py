import asyncio
import queue
from collections.abc import AsyncIterator

import numpy as np
import pyaudiowpatch as pyaudio

from backend.app.core.logging import get_logger

logger = get_logger("client.capture")

TARGET_RATE = 16000


class SystemAudioCapture:
    def __init__(self, chunk_duration_ms: int = 250) -> None:
        self.chunk_duration_ms = chunk_duration_ms
        self._p: pyaudio.PyAudio | None = None
        self._stream: pyaudio.Stream | None = None
        self._device_rate: int = 48000
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=50)

    def _find_loopback_device(self) -> dict:
        self._p = pyaudio.PyAudio()

        wasapi_info = None
        for i in range(self._p.get_host_api_count()):
            info = self._p.get_host_api_info_by_index(i)
            if "WASAPI" in info["name"]:
                wasapi_info = info
                break

        if wasapi_info is None:
            raise RuntimeError("WASAPI not available on this system")

        for i in range(self._p.get_device_count()):
            dev = self._p.get_device_info_by_index(i)
            if dev["hostApi"] == wasapi_info["index"] and dev["isLoopbackDevice"]:
                return dev

        raise RuntimeError("No WASAPI loopback device found")

    def _audio_callback(self, in_data, frame_count, time_info, status):
        raw = np.frombuffer(in_data, dtype=np.float32)

        if self._device_rate != TARGET_RATE:
            ratio = TARGET_RATE / self._device_rate
            new_len = int(len(raw) * ratio)
            indices = np.linspace(0, len(raw) - 1, new_len)
            raw = np.interp(indices, np.arange(len(raw)), raw)

        audio_int16 = (raw * 32767).astype(np.int16)
        audio_bytes = audio_int16.tobytes()

        try:
            self._queue.put_nowait(audio_bytes)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(audio_bytes)
            except queue.Empty:
                pass

        return (None, pyaudio.paContinue)

    def start(self) -> None:
        device = self._find_loopback_device()
        self._device_rate = int(device["defaultSampleRate"])
        native_chunk = int(self._device_rate * self.chunk_duration_ms / 1000)

        logger.info(
            "Loopback: %s (rate=%d, chunk=%d)",
            device["name"],
            self._device_rate,
            native_chunk,
        )

        self._stream = self._p.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=self._device_rate,
            input=True,
            input_device_index=device["index"],
            frames_per_buffer=native_chunk,
            stream_callback=self._audio_callback,
        )
        self._stream.start_stream()

    def stop(self) -> None:
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._p:
            self._p.terminate()

    async def stream(self) -> AsyncIterator[bytes]:
        self.start()
        logger.info("Audio capture started")

        try:
            while True:
                try:
                    audio_bytes = await asyncio.to_thread(self._queue.get, timeout=1.0)
                    yield audio_bytes
                except Exception:
                    await asyncio.sleep(0.01)
        except Exception as e:
            logger.error("Audio capture error: %s", str(e))
        finally:
            self.stop()
