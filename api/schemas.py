"""
schemas.py — Skema Request & Response FastAPI untuk PlateWatch AI API (Stateless)
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel


class BoundingBoxOut(BaseModel):
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class HealthResponse(BaseModel):
    status: str
    auth_required: bool = True
    authenticated: bool = True
    storage: str = "on-device-sqlite"
    models: dict[str, bool] = {}
    model_info: dict[str, str] = {}


class DetectFrameResponse(BaseModel):
    face_detected: bool
    face_covered: bool = False
    plate_detected: bool
    ready_to_capture: bool
    plate_candidate: Optional[str] = None
    boxes: list[BoundingBoxOut] = []
    message: str
    inference_ms: float = 0.0


class AnalyzeFrameResponse(BaseModel):
    timestamp: str
    face_detected: bool
    face_covered: bool = False
    plate_detected: bool
    plate_number: Optional[str] = None
    plate_score: Optional[float] = None
    face_embedding: Optional[list[float]] = None
    boxes: list[BoundingBoxOut] = []
    message: str = ""
    inference_ms: float = 0.0
