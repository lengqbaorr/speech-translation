import asyncio
import json
import time

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from backend.app.core.logging import get_logger
from backend.app.modules.pipeline.streaming_pipeline import StreamingPipeline
from backend.app.modules.asr.streaming_asr import StreamingASR
from backend.app.modules.asr.transcript_stabilizer import StabilizationConfig
from backend.app.modules.asr.text_cleaner import TextCleaner
from backend.app.modules.pipeline.session import StreamingSession
from backend.app.models.asr_result import CommittedSentence
from backend.app.modules.subtitle.buffer import SubtitleBuffer, BufferedSubtitle
from backend.app.modules.subtitle.sequencer import SequenceManager
from backend.app.modules.subtitle.dedup import DeduplicationLayer

logger = get_logger("ws_handler")

AUDIO_QUEUE_MAX = 20
SEGMENT_QUEUE_MAX = 5
SENTENCE_QUEUE_MAX = 5
RESULT_QUEUE_MAX = 10


class WebSocketManager:
    def __init__(self, pipeline: StreamingPipeline) -> None:
        self.pipeline = pipeline
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info("Client connected. Total: %d", len(self.active_connections))

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info("Client disconnected. Total: %d", len(self.active_connections))

    def _is_duplicate(self, text: str, recent_texts: list[str], threshold: float = 0.8) -> bool:
        if not text:
            return False
        curr_words = text.strip().lower().split()
        if not curr_words:
            return False
        for prev_text in recent_texts:
            if not prev_text:
                continue
            prev_words = prev_text.strip().lower().split()
            if not prev_words:
                continue
            min_len = min(len(prev_words), len(curr_words))
            if min_len == 0:
                continue
            matches = sum(1 for i in range(min_len) if prev_words[i] == curr_words[i])
            ratio = matches / max(len(prev_words), len(curr_words))
            if ratio >= threshold:
                logger.debug("Dedup ratio=%.2f (threshold=%.2f): '%s' vs '%s'", ratio, threshold, prev_text[:30], text[:30])
                return True
        return False

    async def handle_audio(self, websocket: WebSocket) -> None:
        session = StreamingSession(
            sample_rate=self.pipeline.config.audio.sample_rate,
        )
        logger.info("Session started: %s", session.session_id)

        streaming_asr = StreamingASR(
                sample_rate=self.pipeline.config.audio.sample_rate,
                window_duration=self.pipeline.config.pipeline.window_duration,
                step_duration=self.pipeline.config.pipeline.step_duration,
                stabilization_config=StabilizationConfig(
                    stable_windows=self.pipeline.config.transcript.stable_windows,
                    similarity_threshold=self.pipeline.config.transcript.similarity_threshold,
                    commit_on_sentence_end=self.pipeline.config.transcript.commit_on_sentence_end,
                    max_tentative_length=self.pipeline.config.transcript.max_tentative_length,
                    tier1_min_prefix_length=self.pipeline.config.transcript.tier1_min_prefix_length,
                    tier1_require_identical=self.pipeline.config.transcript.tier1_require_identical,
                    min_commit_delay=self.pipeline.config.transcript.min_commit_delay,
                    max_tentative_delay=self.pipeline.config.transcript.max_tentative_delay,
                    min_commit_confidence=self.pipeline.config.transcript.min_commit_confidence,
                    force_commit_confidence=self.pipeline.config.transcript.force_commit_confidence,
                    enable_refinement=self.pipeline.config.transcript.enable_refinement,
                    refine_overlap_threshold=self.pipeline.config.transcript.refine_overlap_threshold,
                    refine_confidence_gap=self.pipeline.config.transcript.refine_confidence_gap,
                    context_buffer_size=self.pipeline.config.transcript.context_buffer_size,
                ),
            )

        audio_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=AUDIO_QUEUE_MAX)
        sentence_queue: asyncio.Queue[CommittedSentence] = asyncio.Queue(
            maxsize=SENTENCE_QUEUE_MAX
        )
        result_queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=RESULT_QUEUE_MAX)

        async def _audio_receiver() -> None:
            """Worker 1: WebSocket -> audio_queue."""
            while True:
                data = await websocket.receive_bytes()
                if audio_queue.full():
                    try:
                        audio_queue.get_nowait()
                        session.metrics.frames_dropped += 1
                    except asyncio.QueueEmpty:
                        pass
                await audio_queue.put(data)

        async def _vad_asr_worker() -> None:
            """Worker 2: audio_queue -> VAD -> ASR -> sentence_queue."""
            while True:
                data = await audio_queue.get()
                try:
                    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

                    is_speech = self.pipeline.vad.detect_speech(
                        audio, self.pipeline.config.audio.sample_rate
                    )

                    from backend.app.buffers.ring_buffer import AudioFrame
                    session.frame_ring_buffer.push(AudioFrame(data=audio, is_speech=is_speech))

                    if not is_speech:
                        flushed = streaming_asr.flush_pending()
                        for sentence in flushed:
                            await sentence_queue.put(sentence)
                        continue

                    streaming_asr.add_frame(audio)

                    if not streaming_asr.should_run_asr():
                        continue

                    window_audio = streaming_asr.get_window_audio()
                    if window_audio is None:
                        continue

                    context = streaming_asr.get_asr_context()
                    window_offset = streaming_asr.get_window_start_offset()

                    t_asr = time.time()
                    asr_result = await asyncio.to_thread(
                        self.pipeline.asr._transcribe_sync,
                        window_audio, None, context, window_offset,
                    )
                    asr_ms = (time.time() - t_asr) * 1000
                    session.metrics.record_latency("asr", asr_ms)

                    committed = streaming_asr.process_transcript(asr_result)
                    for sentence in committed:
                        await sentence_queue.put(sentence)
                        logger.info(
                            "ASR stable (%.0fms, conf=%.0f%%): %s",
                            asr_ms,
                            sentence.confidence * 100,
                            sentence.text[:60],
                        )

                except Exception as e:
                    logger.error("VAD+ASR error: %s", str(e))
                    session.metrics.increment_counter("errors")
                finally:
                    audio_queue.task_done()

        async def _translation_worker() -> None:
            """Worker 3: sentence_queue -> clean -> translate -> dedup -> SubtitleBuffer."""
            last_translated_texts: list[str] = []
            text_cleaner = TextCleaner()
            dedup_layer = DeduplicationLayer()
            subtitle_buffer = SubtitleBuffer()
            emit_queue: asyncio.Queue[BufferedSubtitle] = asyncio.Queue(maxsize=10)
            async def _emit(sub: BufferedSubtitle) -> None:
                await emit_queue.put(sub)
            subtitle_buffer.set_emit_callback(_emit)

            async def _subtitle_emitter() -> None:
                sequencer = SequenceManager()
                async def _ordered_emit(data: dict) -> None:
                    await result_queue.put(data)
                sequencer.set_emit_callback(_ordered_emit)

                while True:
                    sub = await emit_queue.get()
                    try:
                        if dedup_layer.is_duplicate(sub.original, sub.translated):
                            logger.debug(
                                "Dedup skipped: '%.40s' -> '%.40s'",
                                sub.original[:40], sub.translated[:40],
                            )
                            continue

                        dedup_layer.record(sub.original, sub.translated)
                        await sequencer.push({
                            "original_text": sub.original,
                            "translated_text": sub.translated,
                            "source_lang": self.pipeline.config.translation.source_lang,
                            "target_lang": self.pipeline.config.translation.target_lang,
                            "session_id": session.session_id,
                            "metrics": {
                                "rtf": round(session.metrics.rtf, 3),
                                "segments": session.metrics.segments_processed,
                                "asr_confidence": round(sub.confidence, 3),
                            },
                        })
                    except asyncio.QueueFull:
                        pass
                    finally:
                        emit_queue.task_done()

            emitter_task = asyncio.create_task(_subtitle_emitter())

            while True:
                sentence = await sentence_queue.get()
                try:
                    if self._is_duplicate(sentence.text, last_translated_texts):
                        logger.debug("Skipping duplicate: %s", sentence.text[:40])
                        last_translated_texts.append(sentence.text)
                        if len(last_translated_texts) > 5:
                            last_translated_texts.pop(0)
                        continue

                    cleaned_text = text_cleaner.clean(sentence.text)

                    context = None
                    if self.pipeline.config.translation.context_enabled:
                        context = streaming_asr.get_translation_context()

                    t_trans = time.time()
                    translated = await self.pipeline.translator.translate(
                        cleaned_text,
                        source_lang=self.pipeline.config.translation.source_lang,
                        target_lang=self.pipeline.config.translation.target_lang,
                        context=context,
                    )
                    trans_ms = (time.time() - t_trans) * 1000
                    session.metrics.record_latency("translation", trans_ms)
                    last_translated_texts.append(sentence.text)
                    if len(last_translated_texts) > 5:
                        last_translated_texts.pop(0)

                    speech_start = session.created_at + sentence.speech_start
                    speech_end = session.created_at + sentence.end_timestamp

                    session.add_translation(cleaned_text, translated)
                    session.add_subtitle(
                        cleaned_text,
                        translated,
                        speech_start=speech_start,
                        speech_end=speech_end,
                    )
                    session.metrics.segments_processed += 1

                    buffered = BufferedSubtitle(
                        original=cleaned_text,
                        translated=translated,
                        speech_start=speech_start,
                        speech_end=speech_end,
                        confidence=sentence.confidence,
                        created_at=time.time(),
                    )
                    await subtitle_buffer.push(buffered)

                    logger.info(
                        "Translation (%.0fms): %s -> %s",
                        trans_ms,
                        cleaned_text[:40],
                        translated[:40],
                    )

                except Exception as e:
                    logger.error("Translation error: %s", str(e))
                    session.metrics.increment_counter("errors")
                finally:
                    sentence_queue.task_done()

        async def _result_sender() -> None:
            """Worker 4: result_queue -> WebSocket."""
            while True:
                result = await result_queue.get()
                try:
                    await websocket.send_text(json.dumps(result, ensure_ascii=False))
                except Exception as e:
                    logger.error("Send error: %s", str(e))
                finally:
                    result_queue.task_done()

        tasks = [
            asyncio.create_task(_audio_receiver()),
            asyncio.create_task(_vad_asr_worker()),
            asyncio.create_task(_translation_worker()),
            asyncio.create_task(_result_sender()),
        ]

        try:
            await asyncio.gather(*tasks)
        except WebSocketDisconnect:
            for task in tasks:
                task.cancel()
            self.disconnect(websocket)
            logger.info(
                "Session %s ended. segments=%d",
                session.session_id,
                session.metrics.segments_processed,
            )
        except Exception as e:
            logger.error("WebSocket error: %s", str(e))
            for task in tasks:
                task.cancel()
            self.disconnect(websocket)
