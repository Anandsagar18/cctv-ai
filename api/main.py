from __future__ import annotations
import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse

from api.db import create_tables
from api.routes import events as events_router
from api.routes import ws as ws_router
from api.routes import media as media_router
from api.routes import stream as stream_router
from api.routes.events import get_events_received_count
from api.routes.ws import manager as ws_manager
from api.schemas import HealthResponse
from monitoring.logger import get_logger
from monitoring.metrics import registry, ws_clients

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("API starting up")
    create_tables()
    logger.info("Database tables ready")
    yield
    logger.info("API shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="CCTV AI — Intrusion Detection API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(events_router.router)
    app.include_router(ws_router.router)
    app.include_router(media_router.router)
    app.include_router(stream_router.router)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health():
        return HealthResponse(
            status="ok",
            events_received=get_events_received_count(),
            connected_clients=ws_manager.client_count,
        )

    @app.get("/metrics", response_class=PlainTextResponse, tags=["system"])
    def metrics():
        ws_clients.set(ws_manager.client_count)
        return registry.render_prometheus()

    storage_dir = Path(os.getenv("OUTPUT_DIR", "storage/events"))
    (storage_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    (storage_dir / "clips").mkdir(parents=True, exist_ok=True)

    frontend_dir = Path("frontend")
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_frontend():
            return FileResponse(str(frontend_dir / "index.html"))

        @app.get("/player", include_in_schema=False)
        def serve_player():
            return FileResponse(str(frontend_dir / "player.html"))

    logger.info("FastAPI app created")
    return app
