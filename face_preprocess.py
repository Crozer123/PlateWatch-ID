"""
face_preprocess.py — Preprocessing & Segmentasi Fokus Wajah (Notebook & API)
==========================================================================

Digunakan di DUA tempat agar domain training dan inferensi API konsisten:
  1. Notebook training (face_detection_yolov26.ipynb & face_detection_yolov11.ipynb)
  2. API backend (api/vision_engine.py) saat mendeteksi & mencocokkan wajah pengendara

Tujuan utama:
  - Menormalkan pencahayaan gelap/bayangan helm (adaptive_face_lighting)
  - Memperketat bounding box agar pas di oval wajah (dahi-dagu, pipi-pipi)
    memanfaatkan 5 landmark wajah (mata kanan, mata kiri, hidung, sudut mulut)
  - Membuat mask segmentasi wajah terarah + melembutkan/menetralkan background
    di luar wajah agar model fokus pada fitur wajah pengguna, bukan rambut, baju,
    atau latar belakang.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import cv2
import numpy as np


def adaptive_face_lighting(img_bgr: np.ndarray, target: float = 138.0) -> tuple[np.ndarray, bool]:
    """
    Tingkatkan keterbacaan wajah pada kondisi gelap / backlit (seperti di bawah atap gerbang
    atau balik kaca helm) menggunakan gamma correction non-linear + CLAHE halus pada kanal L (LAB).
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr, False

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_val = float(gray.mean())
    if mean_val >= 125.0 or mean_val < 6.0:
        return img_bgr, False

    gamma = math.log(target / 255.0) / math.log(max(mean_val, 1.0) / 255.0)
    gamma = float(np.clip(gamma, 0.42, 0.90))
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    enhanced = cv2.LUT(img_bgr, lut)

    lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    return out, True


def _normalize_landmarks(landmarks: Any) -> np.ndarray | None:
    if landmarks is None:
        return None
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.size == 10:
        return arr.reshape(5, 2)
    if arr.shape == (5, 2):
        return arr
    return None


def tighten_face_bbox(
    bbox: tuple[float, float, float, float] | Iterable[float],
    landmarks: Any,
    img_w: int,
    img_h: int,
    min_size_px: int = 12,
) -> tuple[float, float, float, float] | None:
    """
    Memperketat bounding box (xmin, ymin, xmax, ymax) agar fokus ke area oval wajah
    berdasarkan 5 landmark wajah (reye, leye, nose, rmouth, lmouth), menyingkirkan
    rambut berlebih, helm atas, leher, dan bahu, lalu melakukan clamp ke ukuran gambar.
    """
    x1, y1, x2, y2 = (float(v) for v in bbox)
    x1 = max(0.0, min(x1, float(img_w)))
    y1 = max(0.0, min(y1, float(img_h)))
    x2 = max(0.0, min(x2, float(img_w)))
    y2 = max(0.0, min(y2, float(img_h)))

    bw = x2 - x1
    bh = y2 - y1
    if bw < min_size_px or bh < min_size_px:
        return None

    lm = _normalize_landmarks(landmarks)
    if lm is not None:
        reye, leye, nose, rmouth, lmouth = lm[0], lm[1], lm[2], lm[3], lm[4]
        eye_mid = 0.5 * (reye + leye)
        mouth_mid = 0.5 * (rmouth + lmouth)

        inter_ocular = float(np.linalg.norm(leye - reye))
        eye_mouth_dist = float(np.linalg.norm(mouth_mid - eye_mid))

        if inter_ocular >= 4.0 and eye_mouth_dist >= 4.0:
            lm_xmin = float(np.min(lm[:, 0]))
            lm_xmax = float(np.max(lm[:, 0]))
            lm_ymin = float(min(reye[1], leye[1]))
            lm_ymax = float(max(rmouth[1], lmouth[1]))

            face_cx = float(0.75 * 0.5 * (eye_mid[0] + mouth_mid[0]) + 0.25 * nose[0])
            target_w = max(inter_ocular * 2.15, (lm_xmax - lm_xmin) * 1.75)
            target_w = min(target_w, bw * 1.02)

            tight_x1 = min(face_cx - 0.5 * target_w, lm_xmin - 0.35 * inter_ocular)
            tight_x2 = max(face_cx + 0.5 * target_w, lm_xmax + 0.35 * inter_ocular)

            tight_y1 = lm_ymin - 0.55 * eye_mouth_dist
            tight_y2 = lm_ymax + 0.58 * eye_mouth_dist

            # Batasi agar tetap berada di sekitar bbox deteksi awal (hanya memperketat)
            x1 = max(x1, tight_x1)
            x2 = min(x2, tight_x2)
            y1 = max(y1, tight_y1)
            y2 = min(y2, tight_y2)

            # Fallback jika terlalu sempit akibat pose ekstrem
            if (x2 - x1) < min_size_px or (y2 - y1) < min_size_px:
                x1, y1, x2, y2 = (float(v) for v in bbox)

    x1 = max(0.0, min(x1, float(img_w)))
    y1 = max(0.0, min(y1, float(img_h)))
    x2 = max(0.0, min(x2, float(img_w)))
    y2 = max(0.0, min(y2, float(img_h)))

    if (x2 - x1) < min_size_px or (y2 - y1) < min_size_px:
        return None
    return (x1, y1, x2, y2)


def clamp_and_normalize_bbox(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_w: int,
    img_h: int,
    min_size_px: int = 12,
    landmarks: Any = None,
) -> tuple[float, float, float, float] | None:
    """
    Clamp koordinat bbox ke batas gambar, perketat bila ada landmark,
    filter noise kecil, dan konversi ke format YOLO ternormalisasi (xc, yc, w, h).
    """
    tight = tighten_face_bbox((xmin, ymin, xmax, ymax), landmarks, img_w, img_h, min_size_px=min_size_px)
    if tight is None:
        return None

    tx1, ty1, tx2, ty2 = tight
    box_w = tx2 - tx1
    box_h = ty2 - ty1

    xc = (tx1 + box_w / 2.0) / img_w
    yc = (ty1 + box_h / 2.0) / img_h
    nw = box_w / img_w
    nh = box_h / img_h

    return (
        min(max(xc, 0.0), 1.0),
        min(max(yc, 0.0), 1.0),
        min(max(nw, 0.0), 1.0),
        min(max(nh, 0.0), 1.0),
    )


def _parse_face_item(item: Any) -> tuple[tuple[float, float, float, float], np.ndarray | None]:
    """
    Mendukung berbagai representasi wajah:
      - dict {"bbox": (x1,y1,x2,y2), "landmarks": ...}
      - array YuNet 15-nilai [x, y, w, h, lm10..., score]
      - tuple/list 4-nilai (x1, y1, x2, y2)
    """
    if isinstance(item, dict):
        bbox = tuple(float(v) for v in item["bbox"])
        lm = _normalize_landmarks(item.get("landmarks"))
        return bbox, lm

    arr = np.asarray(item, dtype=np.float32).ravel()
    if arr.size >= 14:
        x, y, w, h = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
        lm = _normalize_landmarks(arr[4:14])
        return (x, y, x + w, y + h), lm

    if arr.size >= 4:
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])), None

    raise ValueError(f"Format deteksi wajah tidak dikenali: {item}")


def _skin_likelihood_map(img_bgr: np.ndarray) -> np.ndarray:
    """Estimasi probabilitas area kulit pada ruang warna YCrCb & HSV [0.0..1.0]."""
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    mask_ycrcb = cv2.inRange(ycrcb, np.array([20, 128, 72], dtype=np.uint8), np.array([255, 178, 132], dtype=np.uint8))
    h_ch, s_ch, v_ch = cv2.split(hsv)
    hue_ok = (h_ch <= 28) | (h_ch >= 165)
    mask_hsv = (hue_ok & (s_ch >= 12) & (s_ch <= 230) & (v_ch >= 28)).astype(np.uint8) * 255

    skin = cv2.bitwise_or(mask_ycrcb, mask_hsv)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    skin_f = cv2.GaussianBlur(skin.astype(np.float32) / 255.0, (15, 15), 0)
    return np.clip(skin_f, 0.0, 1.0)


def build_face_focus_mask(img_bgr: np.ndarray, faces: Iterable[Any]) -> np.ndarray:
    """
    Membuat soft segmentation mask (H, W, 1) bernilai [0.0..1.0] yang memfokuskan area wajah:
      - Inti wajah (mata, hidung, mulut/masker, kacamata) dijaga 1.0 penuh
      - Tepi oval wajah mengikuti orientasi kemiringan mata + diperhalus dengan skin likelihood
      - Area luar wajah dilembutkan bertahap ke 0.0
    """
    h, w = img_bgr.shape[:2]
    faces_list = list(faces)
    if not faces_list:
        return np.ones((h, w, 1), dtype=np.float32)

    skin_map = _skin_likelihood_map(img_bgr)
    combined = np.zeros((h, w), dtype=np.float32)
    max_face_dim = 12.0

    for item in faces_list:
        raw_bbox, lm = _parse_face_item(item)
        tight = tighten_face_bbox(raw_bbox, lm, w, h, min_size_px=8)
        if tight is None:
            continue
        x1, y1, x2, y2 = tight
        fw = x2 - x1
        fh = y2 - y1
        max_face_dim = max(max_face_dim, fw, fh)

        cx = int(round((x1 + x2) * 0.5))
        cy = int(round((y1 + y2) * 0.5))

        angle = 0.0
        if lm is not None:
            reye, leye = lm[0], lm[1]
            dx = float(leye[0] - reye[0])
            dy = float(leye[1] - reye[1])
            if abs(dx) >= 2.0:
                if dx < 0:
                    dx, dy = -dx, -dy
                angle = float(np.clip(math.degrees(math.atan2(dy, dx)), -40.0, 40.0))

        outer = np.zeros((h, w), dtype=np.float32)
        inner = np.zeros((h, w), dtype=np.float32)

        outer_axes = (max(4, int(round(fw * 0.54))), max(4, int(round(fh * 0.58))))
        inner_axes = (max(3, int(round(fw * 0.39))), max(3, int(round(fh * 0.43))))

        cv2.ellipse(outer, (cx, cy), outer_axes, angle, 0, 360, 1.0, -1)
        cv2.ellipse(inner, (cx, cy), inner_axes, angle, 0, 360, 1.0, -1)

        # Inti wajah dipertahankan 100%, tepi oval dipandu skin likelihood agar baju/latar tersisih
        face_mask = np.maximum(inner, outer * (0.45 + 0.55 * skin_map))
        combined = np.maximum(combined, face_mask)

    if float(combined.max()) <= 0.0:
        return np.ones((h, w, 1), dtype=np.float32)

    k = max(7, int(round(max_face_dim * 0.14)) | 1)
    k = min(k, 45)
    combined = cv2.GaussianBlur(combined, (k, k), 0)
    return np.clip(combined, 0.0, 1.0)[..., None]


def apply_face_segmentation_with_mask(
    img_bgr: np.ndarray,
    faces: Iterable[Any],
    bg_fill: tuple[int, int, int] = (128, 128, 128),
    bg_keep_alpha: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Menekan area non-wajah (latar belakang, baju, objek pengganggu) dengan blur kuat
    dan peredaman ke warna abu-abu netral sehingga model fokus ke wajah pengendara.
    """
    faces_list = list(faces)
    if not faces_list:
        h, w = img_bgr.shape[:2]
        return img_bgr.copy(), np.ones((h, w, 1), dtype=np.float32)

    mask = build_face_focus_mask(img_bgr, faces_list)
    bg_blurred = cv2.GaussianBlur(img_bgr, (25, 25), 0).astype(np.float32)
    fill = np.array(bg_fill, dtype=np.float32).reshape(1, 1, 3)
    bg_suppressed = bg_blurred * bg_keep_alpha + fill * (1.0 - bg_keep_alpha)

    fg = img_bgr.astype(np.float32)
    out = np.clip(fg * mask + bg_suppressed * (1.0 - mask), 0, 255).astype(np.uint8)
    return out, mask


def apply_face_segmentation(
    img_bgr: np.ndarray,
    faces: Iterable[Any],
    bg_fill: tuple[int, int, int] = (128, 128, 128),
    bg_keep_alpha: float = 0.10,
) -> np.ndarray:
    """Shortcut yang mengembalikan citra tersegmentasi saja."""
    out, _ = apply_face_segmentation_with_mask(
        img_bgr,
        faces,
        bg_fill=bg_fill,
        bg_keep_alpha=bg_keep_alpha,
    )
    return out


def crop_face_aligned_or_focused(
    img_bgr: np.ndarray,
    face: Any,
    out_size: int = 224,
    margin: float = 0.20,
) -> np.ndarray:
    """
    Mengambil crop wajah bersih (sudah disegmentasi agar fokus wajah) ukuran persegi out_size x out_size.
    """
    h, w = img_bgr.shape[:2]
    raw_bbox, lm = _parse_face_item(face)
    tight = tighten_face_bbox(raw_bbox, lm, w, h, min_size_px=8) or raw_bbox
    x1, y1, x2, y2 = tight
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    rx1 = max(0, int(round(cx - 0.5 * side)))
    ry1 = max(0, int(round(cy - 0.5 * side)))
    rx2 = min(w, int(round(cx + 0.5 * side)))
    ry2 = min(h, int(round(cy + 0.5 * side)))

    if rx2 <= rx1 or ry2 <= ry1:
        return cv2.resize(img_bgr, (out_size, out_size), interpolation=cv2.INTER_AREA)

    segmented = apply_face_segmentation(img_bgr, [{"bbox": tight, "landmarks": lm}])
    crop = segmented[ry1:ry2, rx1:rx2]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
