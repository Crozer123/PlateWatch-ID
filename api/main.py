"""
main.py — Entry point PlateWatch AI API Server (Stateless Vision Engine)
========================================================================

Seluruh data SQLite & foto snapshot disimpan langsung di perangkat Android (HP).
Laptop hanya menjalankan layanan ekstraksi Computer Vision (YuNet, SFace, YOLO, EasyOCR).

Jalankan dari folder Deep learning plat:
    python -m api.main
"""

from __future__ import annotations

import logging
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api import routes
from api.config import CORS_ORIGINS, ENV_MODE, HOST, PORT, REQUIRE_AUTH, SECRET_FILE
from api.vision_engine import VisionEngine

logger = logging.getLogger("platewatch.api")


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    eng = VisionEngine()
    eng.load()
    routes.engine = eng
    lan_ip = _detect_lan_ip()
    print("[Storage] Mode=ON-DEVICE SQLite (database & foto tersimpan di HP, bukan di laptop)")
    print(f"[Security] Auth={'AKTIF' if REQUIRE_AUTH else 'NONAKTIF'} | Secret file={SECRET_FILE}")
    print(f"[Server] PlateWatch AI API aktif di http://{HOST}:{PORT} (LAN: http://{lan_ip}:{PORT})")

    yield

    print("[Server] Ditutup.")


app = FastAPI(
    title="PlateWatch AI API",
    description="API inferensi Computer Vision stateless (wajah + plat nomor); SQLite tertanam di HP.",
    version="2.1.0",
    lifespan=lifespan,
    docs_url=None if ENV_MODE == "prod" else "/docs",
    redoc_url=None if ENV_MODE == "prod" else "/redoc",
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Terjadi kesalahan internal server."})


if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

app.include_router(routes.router)


def start() -> None:
    uvicorn.run("api.main:app", host=HOST, port=PORT, reload=False)


if __name__ == "__main__":
    start()
