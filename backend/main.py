"""CyberPredict AI — FastAPI Backend Entry Point (SIH26153).

Serves REST APIs under `/api/*` and, when built, serves the offline React SPA
from `frontend/dist` so the entire platform runs on one local port without internet.
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from contextlib import asynccontextmanager

from backend.api.live_routes import live_router, monitor as live_monitor
from backend.api.platform_routes import platform_router
from backend.api.routes import router as api_router
from backend.app.config import PROJECT_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    if live_monitor.running:
        live_monitor.stop()


app = FastAPI(
    title="CyberPredict AI API",
    description=(
        "Research-grade AI-powered cyberattack forecasting platform (SIH26153). "
        "Separates current intrusion detection from chronological multi-step attack forecasting."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
app.include_router(live_router)
app.include_router(platform_router)

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
else:
    @app.get("/")
    def root_info() -> dict[str, str]:
        return {
            "service": "CyberPredict AI API",
            "docs": "/docs",
            "health": "/api/health",
            "note": "Build frontend (`npm run build` in frontend/) to serve the dashboard here.",
        }
