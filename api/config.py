"""
config.py — Konfigurasi Server AI Stateless & Keamanan PlateWatch API
===================================================================
Seluruh database SQLite & foto snapshot disimpan langsung di HP Android,
sedangkan server laptop fokus hanya pada inferensi model Computer Vision.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
SECRET_FILE = Path(os.getenv("PLATEWATCH_SECRET_FILE", str(BASE_DIR / ".platewatch_secret")))

# Environment & Docs
ENV_MODE = os.getenv("PLATEWATCH_ENV", "dev").strip().lower()

# Model paths (terpisah antara wajah dan plat agar tidak saling menimpa)
_env_face_model = os.getenv("PLATEWATCH_FACE_MODEL", "").strip()
if _env_face_model:
    FACE_YOLO_PATH = Path(_env_face_model)
elif (MODELS_DIR / "face_best.onnx").exists():
    FACE_YOLO_PATH = MODELS_DIR / "face_best.onnx"
elif (MODELS_DIR / "best_overall.pt").exists():
    FACE_YOLO_PATH = MODELS_DIR / "best_overall.pt"
else:
    FACE_YOLO_PATH = MODELS_DIR / "best.pt"

FACE_YOLO_PT_FALLBACK = (
    MODELS_DIR / "best_overall.pt"
    if (MODELS_DIR / "best_overall.pt").exists()
    else MODELS_DIR / "best.pt"
)

PLATE_YOLO_PATH = MODELS_DIR / "plate_best.pt"
if not PLATE_YOLO_PATH.exists() and (MODELS_DIR / "plate_best.onnx").exists():
    PLATE_YOLO_PATH = MODELS_DIR / "plate_best.onnx"

YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
OCR_RESNET_PATH = MODELS_DIR / "ocr_resnet18.onnx"
if not OCR_RESNET_PATH.exists() and (BASE_DIR / "ocr_resnet18.onnx").exists():
    OCR_RESNET_PATH = BASE_DIR / "ocr_resnet18.onnx"

# Server networking & upload guards
HOST = os.getenv("PLATEWATCH_HOST", "0.0.0.0")
PORT = int(os.getenv("PLATEWATCH_PORT", "8001"))
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_PIXELS = 16_000_000     # Maks 16 MP (anti decompression bomb)
MAX_IMAGE_DIMENSION = 4096        # Maks panjang/lebar piksel

# Keamanan API Key, CORS & Rate Limit
REQUIRE_AUTH = os.getenv("PLATEWATCH_REQUIRE_AUTH", "1").strip().lower() not in {"0", "false", "no"}

_raw_cors = os.getenv("PLATEWATCH_CORS_ORIGINS", "").strip()
CORS_ORIGINS: list[str] = [o.strip() for o in _raw_cors.split(",") if o.strip()] if _raw_cors else []

RATE_LIMIT_SCAN_PER_MIN = int(os.getenv("PLATEWATCH_RATE_LIMIT_SCAN", "120"))
AUTH_MAX_FAILURES_PER_MIN = int(os.getenv("PLATEWATCH_AUTH_MAX_FAILURES", "15"))


def load_or_create_api_key() -> str:
    """Ambil API key dari env PLATEWATCH_API_KEY atau buat file secret lokal secara aman."""
    env_key = os.getenv("PLATEWATCH_API_KEY", "").strip()
    if env_key:
        return env_key
    if SECRET_FILE.exists():
        stored = SECRET_FILE.read_text(encoding="utf-8").strip()
        if len(stored) >= 24:
            return stored
    token = secrets.token_urlsafe(32)
    SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    SECRET_FILE.write_text(token + "\n", encoding="utf-8")
    try:
        os.chmod(SECRET_FILE, 0o600)
    except OSError:
        pass
    return token


API_KEY = load_or_create_api_key()
