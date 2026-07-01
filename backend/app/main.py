import asyncio
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket

from backend.app.api.routes import router
from backend.app.api.ws_handler import WebSocketManager
from backend.app.core.config import load_config
from backend.app.core.logging import setup_logging, get_logger
from backend.app.modules.pipeline.streaming_pipeline import StreamingPipeline

config = load_config()
setup_logging(level="INFO")
logger = get_logger("main")

pipeline = StreamingPipeline(config)
ws_manager = WebSocketManager(pipeline)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading models...")
    await asyncio.to_thread(pipeline.load_models)
    logger.info("Models loaded. Server ready.")
    yield
    pipeline.asr.unload_model()
    pipeline.translator.unload_model()
    logger.info("Models unloaded. Server shutdown.")


app = FastAPI(
    title="Speech Translation API",
    description="Real-time speech translation system",
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(router, prefix="/api")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    logger.info("WebSocket endpoint hit")
    await ws_manager.connect(websocket)
    await ws_manager.handle_audio(websocket)


@app.websocket("/ws-test")
async def websocket_test(websocket: WebSocket):
    logger.info("Test WebSocket endpoint hit")
    await websocket.accept()
    await websocket.send_text("connected")
    await websocket.close()


if __name__ == "__main__":
    uvicorn.run(
        "backend.app.main:app",
        host=config.server.host,
        port=config.server.port,
        reload=config.server.reload,
    )
