"""
face_augment_lighting.py — Augmentasi Pencahayaan & Kaca Helm untuk Training Wajah
===================================================================================

PENTING: Augmentasi hanya diterapkan pada split `train` setelah Train/Val split
         supaya TIDAK terjadi data leakage ke set validasi (`val`).

Variasi yang dihasilkan:
  1. dark         : kondisi malam / gerbang kurang cahaya
  2. bright       : cahaya siang terik / overexposed
  3. visor_shadow : bayangan diagonal/atas (simulasi kaca helm atau atap pos)
  4. warm         : lampu sorot kuning / cahaya sore
  5. cool         : lampu LED putih / cuaca mendung
  6. hflip        : cermin horizontal + penyesuaian koordinat YOLO (xc = 1.0 - xc)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def aug_dark(img_bgr: np.ndarray, alpha: float = 0.48, beta: int = -18) -> np.ndarray:
    """Simulasi pencahayaan redup / malam hari di gerbang parkir."""
    return cv2.convertScaleAbs(img_bgr, alpha=alpha, beta=beta)


def aug_bright(img_bgr: np.ndarray, alpha: float = 1.45, beta: int = 20) -> np.ndarray:
    """Simulasi cahaya terang / backlight kuat."""
    return cv2.convertScaleAbs(img_bgr, alpha=alpha, beta=beta)


def aug_visor_shadow(img_bgr: np.ndarray) -> np.ndarray:
    """Simulasi bayangan atap pos parkir / visor helm pada wajah pengendara."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)

    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xg, yg = np.meshgrid(xs, ys)

    # Kombinasi gradien atas-ke-bawah (visor/atap) dan diagonal (cahaya samping)
    grad = np.clip(0.65 * yg + 0.35 * xg, 0.0, 1.0)
    factor = 0.38 + 0.62 * grad
    out *= factor[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def aug_warm(img_bgr: np.ndarray, r_gain: float = 1.18, b_gain: float = 0.82) -> np.ndarray:
    """Simulasi lampu warm white / cahaya sore kekuningan."""
    warm = img_bgr.astype(np.float32)
    warm[:, :, 2] = np.clip(warm[:, :, 2] * r_gain, 0.0, 255.0)
    warm[:, :, 0] = np.clip(warm[:, :, 0] * b_gain, 0.0, 255.0)
    return warm.astype(np.uint8)


def aug_cool(img_bgr: np.ndarray, b_gain: float = 1.15, r_gain: float = 0.88) -> np.ndarray:
    """Simulasi lampu LED putih / langit mendung."""
    cool = img_bgr.astype(np.float32)
    cool[:, :, 0] = np.clip(cool[:, :, 0] * b_gain, 0.0, 255.0)
    cool[:, :, 2] = np.clip(cool[:, :, 2] * r_gain, 0.0, 255.0)
    return cool.astype(np.uint8)


def aug_hflip_with_boxes(img_bgr: np.ndarray, yolo_labels: list[str]) -> tuple[np.ndarray, list[str]]:
    """Flip gambar secara horizontal dan perbarui x_center pada label YOLO (xc_new = 1.0 - xc)."""
    flipped_img = cv2.flip(img_bgr, 1)
    flipped_labels: list[str] = []
    for line in yolo_labels:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = parts[0]
        xc, yc, bw, bh = (float(v) for v in parts[1:])
        xc_new = min(max(1.0 - xc, 0.0), 1.0)
        flipped_labels.append(f"{cls_id} {xc_new:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return flipped_img, flipped_labels


LIGHTING_AUGMENTATIONS: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
    ("dark", aug_dark),
    ("bright", aug_bright),
    ("visor_shadow", aug_visor_shadow),
    ("warm", aug_warm),
    ("cool", aug_cool),
]


def augment_yolo_train_split(
    yolo_root: str | Path,
    include_hflip: bool = True,
    jpeg_quality: int = 92,
) -> dict[str, int]:
    """
    Terapkan augmentasi pencahayaan & flip horizontal HANYA pada split `train`.
    Split `val` tidak disentuh agar evaluasi metrik tetap jujur dan bebas data leakage.
    """
    root = Path(yolo_root)
    img_dir = root / "images" / "train"
    lbl_dir = root / "labels" / "train"

    orig_images = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS and "__aug_" not in p.stem
    )

    added_count = 0
    for img_path in orig_images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        label_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not label_lines:
            continue
        label_text = "\n".join(label_lines)

        for suffix, fn in LIGHTING_AUGMENTATIONS:
            aug_img = fn(img)
            out_img = img_dir / f"{img_path.stem}__aug_{suffix}.jpg"
            out_lbl = lbl_dir / f"{img_path.stem}__aug_{suffix}.txt"
            cv2.imwrite(str(out_img), aug_img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            out_lbl.write_text(label_text, encoding="utf-8")
            added_count += 1

        if include_hflip:
            flip_img, flip_labels = aug_hflip_with_boxes(img, label_lines)
            if flip_labels:
                out_img = img_dir / f"{img_path.stem}__aug_hflip.jpg"
                out_lbl = lbl_dir / f"{img_path.stem}__aug_hflip.txt"
                cv2.imwrite(str(out_img), flip_img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                out_lbl.write_text("\n".join(flip_labels), encoding="utf-8")
                added_count += 1

    return {
        "original_train": len(orig_images),
        "augmented_added": added_count,
        "total_train": len(orig_images) + added_count,
    }
