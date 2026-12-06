"""
routes.py — FastAPI Endpoints Stateless Vision Inference (DB SQLite tertanam di HP)
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from . import config
from .config import MAX_FILE_SIZE, MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS
from .schemas import AnalyzeFrameResponse, DetectFrameResponse, HealthResponse
from .security import (
    enforce_scan_rate_limit,
    extract_api_key,
    is_valid_api_key,
    require_api_key,
    validate_image_magic_bytes,
)
from .vision_engine import VisionEngine

router = APIRouter()

engine: Optional[VisionEngine] = None


def _ensure_ready() -> VisionEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Layanan PlateWatch AI belum siap.")
    return engine


def _decode_upload(raw_bytes: bytes) -> np.ndarray:
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="File gambar kosong.")
    if len(raw_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"Ukuran file maksimal {MAX_FILE_SIZE // (1024 * 1024)} MB.")
    validate_image_magic_bytes(raw_bytes)

    arr = np.frombuffer(raw_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise HTTPException(status_code=422, detail="Gambar tidak valid atau rusak.")

    h, w = img.shape[:2]
    if h > MAX_IMAGE_DIMENSION or w > MAX_IMAGE_DIMENSION or (h * w) > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=f"Resolusi gambar melebihi batas aman ({MAX_IMAGE_DIMENSION}px).",
        )
    return img


@router.get("/", tags=["Info"])
def root() -> dict[str, Any]:
    return {
        "name": "PlateWatch AI API",
        "version": "2.1.0",
        "status": "ok",
        "storage": "on-device-sqlite",
        "auth_required": config.REQUIRE_AUTH,
    }


@router.get("/health", response_model=HealthResponse, tags=["Info"])
def health(request: Request) -> HealthResponse:
    authed = is_valid_api_key(extract_api_key(request))
    if not authed:
        return HealthResponse(
            status="ok",
            auth_required=config.REQUIRE_AUTH,
            authenticated=False,
            storage="on-device-sqlite",
        )

    eng = _ensure_ready()
    return HealthResponse(
        status="ok",
        auth_required=config.REQUIRE_AUTH,
        authenticated=True,
        storage="on-device-sqlite",
        models=eng.status_flags(),
        model_info=eng.model_details(),
    )


@router.post(
    "/detect-frame",
    response_model=DetectFrameResponse,
    tags=["Vision AI"],
    dependencies=[Depends(require_api_key), Depends(enforce_scan_rate_limit)],
)
async def detect_frame(file: UploadFile = File(...)) -> DetectFrameResponse:
    eng = _ensure_ready()
    raw = await file.read(MAX_FILE_SIZE + 1)
    img_bgr = await asyncio.to_thread(_decode_upload, raw)
    res = await asyncio.to_thread(eng.detect_frame_presence, img_bgr)
    return DetectFrameResponse(**res)


@router.post(
    "/analyze-frame",
    response_model=AnalyzeFrameResponse,
    tags=["Vision AI"],
    dependencies=[Depends(require_api_key), Depends(enforce_scan_rate_limit)],
)
async def analyze_frame(file: UploadFile = File(...)) -> AnalyzeFrameResponse:
    eng = _ensure_ready()
    raw = await file.read(MAX_FILE_SIZE + 1)
    img_bgr = await asyncio.to_thread(_decode_upload, raw)
    t0 = time.perf_counter()
    analysis = await asyncio.to_thread(eng.analyze_full, img_bgr)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    now_iso = datetime.now().isoformat(timespec="seconds")

    face_ok = bool(analysis.get("face_detected"))
    plate_ok = bool(analysis.get("plate_detected"))
    face_covered = bool(analysis.get("face_covered", False))

    if not face_ok or not plate_ok:
        missing = []
        if not face_ok:
            missing.append("wajah")
        if not plate_ok:
            missing.append("plat nomor")
        msg = (
            "Wajah anda tertutup, mohon untuk diperlihatkan wajahnya."
            if face_covered
            else f"Tidak dapat membaca {' dan '.join(missing)}. Arahkan kamera dengan jelas."
        )
    else:
        msg = "Ekstraksi wajah & plat nomor berhasil."

    return AnalyzeFrameResponse(
        timestamp=now_iso,
        face_detected=face_ok,
        face_covered=face_covered,
        plate_detected=plate_ok,
        plate_number=analysis.get("plate_number"),
        plate_score=analysis.get("plate_score"),
        face_embedding=analysis.get("face_embedding"),
        boxes=analysis.get("boxes", []),
        message=msg,
        inference_ms=elapsed_ms,
    )
