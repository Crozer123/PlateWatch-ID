"""
security.py — Autentikasi API Key, Rate Limiting & Validasi Upload
"""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque
from typing import Optional

from fastapi import HTTPException, Request

from . import config


class SlidingWindowLimiter:
    """Rate limiter sliding-window thread-safe per alamat IP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, limit: int, window_seconds: float = 60.0) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True

    def count_recent(self, key: str, window_seconds: float = 60.0) -> int:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            return len(q)

    def record(self, key: str, window_seconds: float = 60.0) -> int:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            q.append(now)
            return len(q)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_rate_limiter = SlidingWindowLimiter()
_auth_failures = SlidingWindowLimiter()


def reset_limiters() -> None:
    """Reset state rate limiter & auth failures (berguna saat unit testing)."""
    _rate_limiter.reset()
    _auth_failures.reset()


def extract_client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def extract_api_key(request: Request) -> Optional[str]:
    header_key = request.headers.get("X-API-Key")
    if header_key:
        return header_key.strip()
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return token
    return None


def is_valid_api_key(token: Optional[str]) -> bool:
    if not config.REQUIRE_AUTH:
        return True
    if not token or not config.API_KEY:
        return False
    return hmac.compare_digest(token.encode("utf-8"), config.API_KEY.encode("utf-8"))


def require_api_key(request: Request) -> None:
    if not config.REQUIRE_AUTH:
        return
    ip = extract_client_ip(request)
    if _auth_failures.count_recent(f"fail:{ip}", 60.0) >= config.AUTH_MAX_FAILURES_PER_MIN:
        raise HTTPException(
            status_code=429,
            detail="Terlalu banyak percobaan autentikasi gagal. Coba lagi 1 menit.",
        )
    token = extract_api_key(request)
    if not is_valid_api_key(token):
        _auth_failures.record(f"fail:{ip}", 60.0)
        raise HTTPException(
            status_code=401,
            detail="API Key tidak valid atau belum diisi.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def enforce_scan_rate_limit(request: Request) -> None:
    ip = extract_client_ip(request)
    if not _rate_limiter.allow(f"scan:{ip}", config.RATE_LIMIT_SCAN_PER_MIN, 60.0):
        raise HTTPException(status_code=429, detail="Batas permintaan scan tercapai. Tunggu sebentar.")


def validate_image_magic_bytes(raw_bytes: bytes) -> None:
    """Pastikan file yang diunggah benar-benar citra (JPEG/PNG/WEBP/BMP) via magic bytes."""
    if len(raw_bytes) < 12:
        raise HTTPException(status_code=422, detail="File gambar terlalu kecil atau rusak.")
    is_jpeg = raw_bytes[:3] == b"\xff\xd8\xff"
    is_png = raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    is_webp = raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"
    is_bmp = raw_bytes[:2] == b"BM"
    if not (is_jpeg or is_png or is_webp or is_bmp):
        raise HTTPException(status_code=415, detail="Format file tidak didukung. Gunakan JPG, PNG, atau WEBP.")
