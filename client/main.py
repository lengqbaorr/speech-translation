import asyncio
import queue
import threading

from client.capture.system_audio import SystemAudioCapture
from client.network.ws_client import WebSocketClient
from client.ui.app import SubtitleWindow


def on_translation_result(data: dict, result_queue: queue.Queue) -> None:
    result_queue.put_nowait(data)


def run_async_loop(result_queue: queue.Queue, status_queue: queue.Queue) -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    client = WebSocketClient("ws://localhost:8000/ws")
    capture = SystemAudioCapture()

    client.on_message(lambda data: on_translation_result(data, result_queue))

    async def main():
        try:
            await client.connect()
            status_queue.put_nowait("Connected. Capturing audio...")
        except Exception as e:
            status_queue.put_nowait(f"Connection failed: {e}")
            return

        async def send_audio():
            try:
                async for chunk in capture.stream():
                    await client.send(chunk)
            except Exception as e:
                status_queue.put_nowait(f"Audio error: {e}")

        async def receive_results():
            try:
                await client.receive_loop()
            except Exception as e:
                status_queue.put_nowait(f"Receive error: {e}")

        await asyncio.gather(send_audio(), receive_results())

    loop.run_until_complete(main())


def main() -> None:
    result_queue: queue.Queue = queue.Queue()
    status_queue: queue.Queue = queue.Queue()

    async_thread = threading.Thread(
        target=run_async_loop,
        args=(result_queue, status_queue),
        daemon=True,
    )
    async_thread.start()

    ui = SubtitleWindow(result_queue, status_queue)
    ui.run()


if __name__ == "__main__":
    main()
