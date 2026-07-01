import json
from typing import Callable, Optional

import websockets

from backend.app.core.logging import get_logger

logger = get_logger("client.network")


class WebSocketClient:
    def __init__(self, uri: str = "ws://localhost:8000/ws") -> None:
        self.uri = uri
        self.ws = None
        self._on_message: Optional[Callable] = None

    async def connect(self) -> None:
        try:
            self.ws = await websockets.connect(self.uri)
            logger.info("Connected to server: %s", self.uri)
        except Exception as e:
            logger.error("Connection failed: %s", str(e))
            raise

    async def send(self, data: bytes) -> None:
        if self.ws:
            await self.ws.send(data)

    async def receive_loop(self) -> None:
        if not self.ws:
            return

        try:
            async for message in self.ws:
                data = json.loads(message)
                if self._on_message:
                    self._on_message(data)
        except websockets.ConnectionClosed:
            logger.info("Connection closed")

    def on_message(self, callback: Callable) -> None:
        self._on_message = callback

    async def close(self) -> None:
        if self.ws:
            await self.ws.close()
            logger.info("Connection closed")
