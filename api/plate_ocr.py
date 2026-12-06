"""
plate_ocr.py — Deteksi ROI Plat Nomor Indonesia + Segmentasi Baris Utama + OCR ResNet-18 ONNX
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

OCR_CLASSES = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
]


def _upscale_to_height(img: np.ndarray, target_h: int = 160) -> np.ndarray:
    h, w = img.shape[:2]
    if h <= 0 or w <= 0 or h == target_h:
        return img
    scale = target_h / float(h)
    target_w = max(16, int(round(w * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(img, (target_w, target_h), interpolation=interp)


def _enhance_plate(plate_img: np.ndarray) -> np.ndarray:
    h, w = plate_img.shape[:2]
    if 0 < w < 480:
        scale = 480.0 / w
        plate_img = cv2.resize(
            plate_img,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_LANCZOS4,
        )

    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY) if len(plate_img.shape) == 3 else plate_img.copy()
    H, W = gray.shape
    inner = gray[int(H * 0.12):int(H * 0.85), int(W * 0.08):int(W * 0.92)]
    if inner.size == 0:
        inner = gray

    blur_score = float(cv2.Laplacian(inner, cv2.CV_64F).var())
    brightness = float(np.mean(inner))
    med_brightness = float(np.median(inner))
    is_blur = blur_score < 160.0
    # Plat hitam (teks putih di latar gelap) memiliki median rendah; jika langsung di-MORPH_CLOSE
    # lalu dibagi bg, teks putihnya ikut terhapus. Balik dulu menjadi gelap-di-terang.
    is_black_plate = med_brightness < 115.0
    is_dark = (not is_black_plate) and (brightness < 120.0)

    h_denoise = 6 if (is_blur or is_dark or is_black_plate) else 3
    clean = cv2.fastNlMeansDenoising(gray, None, h=h_denoise, templateWindowSize=7, searchWindowSize=21)

    if is_black_plate:
        clean = 255 - clean
    elif is_dark:
        lut = np.array([((i / 255.0) ** 0.72) * 255 for i in range(256)], dtype=np.uint8)
        clean = cv2.LUT(clean, lut)

    k_size = max(21, int(H * 0.25) | 1)
    if k_size % 2 == 0:
        k_size += 1
    kernel_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    bg = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_bg)
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=5)
    flat = cv2.divide(clean, bg, scale=255)

    blur_u = cv2.GaussianBlur(flat, (0, 0), sigmaX=1.2 if is_blur else 1.0)
    sharp = cv2.addWeighted(flat, 1.65 if is_blur else 1.5, blur_u, -0.65 if is_blur else -0.5, 0)

    inner_sharp = sharp[int(H * 0.12):int(H * 0.85), int(W * 0.08):int(W * 0.92)]
    if inner_sharp.size == 0:
        inner_sharp = sharp
    otsu_t, _ = cv2.threshold(inner_sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    margin = 32 if is_blur else 22
    low = max(10, otsu_t - margin)
    high = min(245, otsu_t + margin)
    if high > low:
        result = np.clip((sharp.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    else:
        result = sharp

    border_val = 255 if np.mean(inner_sharp) >= 127 else 0
    if H > 6 and W > 6:
        result[:3, :] = border_val
        result[-3:, :] = border_val
        result[:, :3] = border_val
        result[:, -3:] = border_val
    result = cv2.copyMakeBorder(result, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=border_val)
    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)


def _extract_components(binary_mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    h_img, w_img = binary_mask.shape
    min_area = max(20, int(0.0006 * h_img * w_img))
    boxes = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if w <= 0 or h <= 0:
            continue
        aspect = h / float(w)
        if (
            (0.10 * h_img <= h <= 0.88 * h_img)
            and (w <= 0.35 * w_img)
            and (0.7 <= aspect <= 7.5)
            and area >= min_area
        ):
            boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def _split_main_and_date_rows(
    raw_boxes: list[tuple[int, int, int, int]],
    h_img: int,
    roi_top_ratio: float,
) -> tuple[list[tuple[int, int, int, int]], Optional[tuple[int, int, int, int]], bool, Optional[tuple[int, int, int, int]]]:
    if not raw_boxes:
        return [], None, False, None

    upper_boxes = [b for b in raw_boxes if (b[1] + b[3] / 2.0) <= h_img * roi_top_ratio]
    pool = upper_boxes if len(upper_boxes) >= 3 else raw_boxes

    best_group: list[tuple[int, int, int, int]] = []
    best_score = -1.0
    for _, ay, _, ah in pool:
        acy = ay + ah / 2.0
        group = [
            b for b in pool
            if abs((b[1] + b[3] / 2.0) - acy) <= 0.45 * ah
            and 0.55 * ah <= b[3] <= 1.75 * ah
        ]
        if not group:
            continue
        med_h = float(np.median([b[3] for b in group]))
        rel_h = med_h / max(1.0, float(h_img))
        upper_bonus = 0.35 if acy <= h_img * 0.65 else 0.0
        score = min(len(group), 9) * rel_h + upper_bonus
        if score > best_score:
            best_score = score
            best_group = group

    if not best_group:
        return [], None, False, None

    best_group.sort(key=lambda b: b[0])
    mx1 = min(b[0] for b in best_group)
    my1 = min(b[1] for b in best_group)
    mx2 = max(b[0] + b[2] for b in best_group)
    my2 = max(b[1] + b[3] for b in best_group)
    main_box = (mx1, my1, mx2, my2)
    main_med_h = float(np.median([b[3] for b in best_group]))

    date_candidates = [
        b for b in raw_boxes
        if (b[1] + b[3] / 2.0) > max(my2 - 0.1 * main_med_h, h_img * (roi_top_ratio - 0.08))
        and (0.20 * main_med_h <= b[3] <= 0.72 * main_med_h)
        and b not in best_group
    ]

    has_date = len(date_candidates) >= 2
    date_box = None
    if has_date:
        date_box = (
            min(b[0] for b in date_candidates),
            min(b[1] for b in date_candidates),
            max(b[0] + b[2] for b in date_candidates),
            max(b[1] + b[3] for b in date_candidates),
        )

    return best_group, main_box, has_date, date_box


def segment_plate(
    plate_img: np.ndarray,
    roi_top_ratio: float = 0.72,
) -> tuple[list[tuple[int, int, int, int]], Optional[tuple[int, int, int, int]], bool, Optional[tuple[int, int, int, int]], bool]:
    if plate_img is None or plate_img.size == 0:
        return [], None, False, None, False

    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY) if len(plate_img.shape) == 3 else plate_img.copy()
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    h_img, w_img = gray.shape
    block_size = max(15, (min(h_img, w_img) // 5) | 1)
    if block_size % 2 == 0:
        block_size += 1

    passes = [
        (cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 9), False),
        (cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, -9), True),
        (cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1], False),
        (cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], True),
    ]

    best_result: tuple[
        list[tuple[int, int, int, int]],
        Optional[tuple[int, int, int, int]],
        bool,
        Optional[tuple[int, int, int, int]],
        bool,
    ] = ([], None, False, None, False)
    best_rank = (-1, -1, -1.0)

    for mask, is_bright_text in passes:
        raw = _extract_components(mask)
        main_boxes, main_box, has_date, date_box = _split_main_and_date_rows(raw, h_img, roi_top_ratio)
        if not main_boxes:
            continue
        med_h = float(np.median([b[3] for b in main_boxes]))
        rank = (min(len(main_boxes), 9), 1 if has_date else 0, med_h)
        if rank > best_rank:
            best_rank = rank
            best_result = (main_boxes, main_box, has_date, date_box, is_bright_text)

    return best_result


class PlateResNetOCR:
    """Detektor area plat Indonesia + pembaca karakter menggunakan ocr_resnet18.onnx."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.classes = OCR_CLASSES
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def _preprocess_char(self, char_img: np.ndarray, is_bright_text: Optional[bool] = None) -> np.ndarray:
        gray = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY) if len(char_img.shape) == 3 else char_img.copy()
        if is_bright_text is True:
            gray = 255 - gray
        elif is_bright_text is None:
            border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
            if np.mean(border) < 127:
                gray = 255 - gray

        resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        img_3ch = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
        img_chw = np.transpose(img_3ch, (2, 0, 1))
        img_norm = (img_chw - self.mean) / self.std
        return np.expand_dims(img_norm, axis=0)

    def _classify_chars(
        self,
        img: np.ndarray,
        char_boxes: list[tuple[int, int, int, int]],
        is_bright_text: bool,
    ) -> tuple[str, float]:
        if not char_boxes:
            return "", 0.0

        h_img, w_img = img.shape[:2]
        med_y1 = int(np.median([b[1] for b in char_boxes]))
        med_y2 = int(np.median([b[1] + b[3] for b in char_boxes]))
        med_h = float(np.median([b[3] for b in char_boxes]))

        chars: list[str] = []
        confs: list[float] = []
        for x, y, w, h in char_boxes:
            y1, y2 = y, y + h
            # Jika ada bagian karakter terputus (mis. garis atas angka '5'), sejajarkan
            # rentang vertikalnya ke tinggi median baris agar bagian yang terpisah ikut terbaca.
            if med_h > 0 and h < 0.80 * med_h:
                y1 = min(y1, med_y1)
                y2 = max(y2, med_y2)
            pad = max(2, int(round(0.06 * (y2 - y1))))
            crop = img[max(0, y1 - pad):min(h_img, y2 + pad), max(0, x - pad):min(w_img, x + w + pad)]
            if crop.size == 0:
                continue
            blob = self._preprocess_char(crop, is_bright_text=is_bright_text)
            logits = self.session.run(None, {self.input_name: blob})[0][0]
            exp = np.exp(logits - np.max(logits))
            probs = exp / np.sum(exp)
            idx = int(np.argmax(probs))
            chars.append(self.classes[idx])
            confs.append(float(probs[idx]))

        if not chars:
            return "", 0.0
        return "".join(chars), float(np.mean(confs))

    @staticmethod
    def _deskew_if_tilted(plate_img: np.ndarray) -> np.ndarray:
        """Straighten a mildly tilted plate crop (+/- 1.8..18 deg) using main-row character centers."""
        work = _upscale_to_height(plate_img, target_h=160)
        char_boxes, _, _, _, _ = segment_plate(work, roi_top_ratio=0.75)
        if len(char_boxes) < 4:
            return plate_img
        xs = np.array([b[0] + b[2] / 2.0 for b in char_boxes], dtype=np.float32)
        ys = np.array([b[1] + b[3] / 2.0 for b in char_boxes], dtype=np.float32)
        if float(xs.max() - xs.min()) < 40.0:
            return plate_img
        slope = float(np.polyfit(xs, ys, 1)[0])
        angle_deg = float(np.degrees(np.arctan(slope)))
        if not (1.8 <= abs(angle_deg) <= 18.0):
            return plate_img
        h, w = plate_img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
        return cv2.warpAffine(plate_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def read_plate_crop(self, plate_img: np.ndarray) -> tuple[Optional[str], float]:
        if plate_img is None or plate_img.size == 0:
            return None, 0.0

        candidates = [plate_img]
        deskewed = self._deskew_if_tilted(plate_img)
        if deskewed is not plate_img:
            candidates.append(deskewed)

        best_text = ""
        best_conf = 0.0
        best_score = -1.0

        for src_img in candidates:
            for cand_img in (_enhance_plate(src_img), src_img):
                work = _upscale_to_height(cand_img, target_h=160)
                char_boxes, _, _, _, is_bright_text = segment_plate(work, roi_top_ratio=0.72)
                text, conf = self._classify_chars(work, char_boxes, is_bright_text)
                n = len(char_boxes)
                len_bonus = 0.25 if 4 <= n <= 9 else (-0.2 if n < 3 else 0.0)
                score = conf + len_bonus if text else -1.0
                if score > best_score:
                    best_score = score
                    best_text = text
                    best_conf = conf

        return (best_text or None), best_conf

    @staticmethod
    def _propose_char_row_boxes(enhanced_gray: np.ndarray, W: int, H: int) -> list[tuple[float, tuple[int, int, int, int]]]:
        """
        Directly group character-sized strokes along tilted rows (using top-hat for black plates
        and black-hat for white plates) so plates mounted on matching dark/bright bodies aren't lost
        when morphological closing merges with surrounding vehicle trim.
        """
        proposals: list[tuple[float, tuple[int, int, int, int]]] = []
        k_size = max(19, (min(W, H) // 24) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
        min_area = max(60, int(0.00018 * W * H))

        for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
            resp = cv2.morphologyEx(enhanced_gray, op, kernel)
            _, mask = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            cands: list[tuple[int, int, int, int]] = []
            for i in range(1, num_labels):
                x, y, w, h, area = stats[i]
                if (
                    16 <= h <= 0.22 * H
                    and 4 <= w <= 0.20 * W
                    and 0.85 <= h / float(max(1, w)) <= 6.0
                    and area >= min_area
                ):
                    cands.append((int(x), int(y), int(w), int(h)))
            if len(cands) < 4:
                continue

            for ax, ay, aw, ah in cands:
                acx, acy = ax + aw / 2.0, ay + ah / 2.0
                row = [
                    b for b in cands
                    if abs((b[1] + b[3] / 2.0) - acy) <= 0.45 * ah + 0.18 * abs((b[0] + b[2] / 2.0) - acx)
                    and 0.52 * ah <= b[3] <= 1.85 * ah
                ]
                if len(row) < 4:
                    continue
                rx1 = min(b[0] for b in row)
                ry1 = min(b[1] for b in row)
                rx2 = max(b[0] + b[2] for b in row)
                ry2 = max(b[1] + b[3] for b in row)
                rw, rh = rx2 - rx1, ry2 - ry1
                if rw < max(80, int(0.18 * W)):
                    continue
                med_h = float(np.median([b[3] for b in row]))
                pad_x = max(12, int(round(rw * 0.08)))
                pad_top = max(10, int(round(med_h * 0.30)))
                pad_bot = max(14, int(round(med_h * 0.85)))
                bx1 = max(0, rx1 - pad_x)
                by1 = max(0, ry1 - pad_top)
                bx2 = min(W, rx2 + pad_x)
                by2 = min(H, ry2 + pad_bot)
                bw, bh = bx2 - bx1, by2 - by1
                aspect = bw / float(bh + 1e-5)
                area_ratio = (bw * bh) / float(max(1, W * H))
                if 1.4 <= aspect <= 5.8 and 0.004 <= area_ratio <= 0.45:
                    cx, cy = bx1 + bw / 2.0, by1 + bh / 2.0
                    dist_center = abs(cx - W / 2.0) / float(W)
                    prior = (min(len(row), 9) * 0.12 + min(area_ratio, 0.20)) * (1.2 - dist_center) * (1.2 if cy > H * 0.30 else 0.7)
                    proposals.append((prior, (bx1, by1, bw, bh)))

        return proposals

    def detect_plate_box(
        self,
        img_bgr: np.ndarray,
        face_boxes_px: Optional[list[tuple[float, float, float, float]]] = None,
    ) -> Optional[tuple[int, int, int, int]]:
        if img_bgr is None or img_bgr.size == 0:
            return None

        H, W = img_bgr.shape[:2]

        # Step 1: Cek jika input sudah berupa close-up plat penuh (putih maupun hitam).
        if (W / float(max(1, H))) >= 1.45:
            probe = _upscale_to_height(img_bgr, target_h=160)
            p_boxes, p_main_box, p_has_date, p_date_box, _ = segment_plate(probe, roi_top_ratio=0.72)
            if len(p_boxes) >= 4:
                pH, pW = probe.shape[:2]
                span_w = (max(b[0] + b[2] for b in p_boxes) - min(b[0] for b in p_boxes)) / float(pW)
                mean_h = float(np.mean([b[3] for b in p_boxes])) / float(pH)
                if span_w >= 0.45 and mean_h >= 0.22:
                    if p_has_date and p_main_box is not None and pH > 0:
                        scale_y = H / float(pH)
                        main_y1 = int(round(p_main_box[1] * scale_y))
                        main_y2 = int(round(p_main_box[3] * scale_y))
                        main_h = max(1, main_y2 - main_y1)
                        top_y = max(0, main_y1 - max(6, int(round(main_h * 0.28))))
                        if p_date_box is not None:
                            date_y1 = int(round(p_date_box[1] * scale_y))
                            bot_y = min(H, (main_y2 + date_y1) // 2) if date_y1 > main_y2 else min(H, main_y2 + max(4, int(round(main_h * 0.15))))
                        else:
                            bot_y = min(H, main_y2 + max(4, int(round(main_h * 0.18))))
                        if bot_y - top_y >= max(12, int(H * 0.30)):
                            return (0, top_y, W, bot_y)
                    return (0, 0, W, H)

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr.copy()
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blur = cv2.GaussianBlur(enhanced, (5, 5), 0)

        _, thresh_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask_otsu = cv2.morphologyEx(thresh_otsu, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
        _, thresh_hi = cv2.threshold(gray, 155, 255, cv2.THRESH_BINARY)
        mask_hi = cv2.morphologyEx(thresh_hi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5)))
        edges = cv2.Canny(blur, 50, 150)
        mask_edge = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7)))
        mask_edge = cv2.dilate(mask_edge, np.ones((3, 3), np.uint8), iterations=1)

        # Mask khusus plat hitam (teks putih terang di atas dasar gelap):
        # Top-hat menonjolkan huruf terang tanpa ikut mengambil background gelap/bodi motor,
        # lalu di-close horizontal + vertikal agar baris utama & tanggal menyatu dengan margin aman.
        tophat = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19)))
        _, thresh_tophat = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask_black_tophat = cv2.morphologyEx(
            thresh_tophat, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 19))
        )
        mask_black_tophat = cv2.dilate(mask_black_tophat, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5)), iterations=1)

        # Tambahan mask dark-plate inverse Otsu untuk plat hitam berkontras jelas
        _, thresh_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask_black_inv = cv2.morphologyEx(thresh_inv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))

        raw_boxes: list[tuple[float, tuple[int, int, int, int]]] = self._propose_char_row_boxes(enhanced, W, H)
        for is_tophat, mask in (
            (False, mask_otsu),
            (False, mask_hi),
            (False, mask_edge),
            (True, mask_black_tophat),
            (False, mask_black_inv),
        ):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if is_tophat:
                    # Tophat mengetatkan kotak pada huruf putihnya saja; beri padding agar
                    # margin plat hitam tidak terpotong & huruf tidak menempel tepi crop.
                    pad_x = max(6, int(round(w * 0.08)))
                    pad_y_top = max(6, int(round(h * 0.30)))
                    pad_y_bot = max(8, int(round(h * 0.45)))
                    x1_p = max(0, x - pad_x)
                    y1_p = max(0, y - pad_y_top)
                    x2_p = min(W, x + w + pad_x)
                    y2_p = min(H, y + h + pad_y_bot)
                    x, y, w, h = x1_p, y1_p, x2_p - x1_p, y2_p - y1_p

                area_ratio = (w * h) / float(max(1, W * H))
                aspect = w / float(h + 1e-5)
                if area_ratio < 0.003 or area_ratio > 0.45:
                    continue
                if not (1.4 <= aspect <= 5.8) or w < 45 or h < 18:
                    continue
                if face_boxes_px:
                    overlaps_face = any(
                        max(0.0, min(x + w, fx2) - max(float(x), fx1))
                        * max(0.0, min(y + h, fy2) - max(float(y), fy1))
                        / float(max(1, w * h))
                        > 0.25
                        for fx1, fy1, fx2, fy2 in face_boxes_px
                    )
                    if overlaps_face:
                        continue
                cx, cy = x + w / 2.0, y + h / 2.0
                dist_center = abs(cx - W / 2.0) / float(W)
                prior = area_ratio * (1.2 - dist_center) * (1.3 if cy > H * 0.45 else 0.7)
                raw_boxes.append((prior, (x, y, w, h)))

        if not raw_boxes:
            return None

        raw_boxes.sort(key=lambda item: -item[0])
        unique_boxes: list[tuple[int, int, int, int]] = []
        for _, box in raw_boxes:
            bx, by, bw, bh = box
            dup = False
            for ux, uy, uw, uh in unique_boxes:
                inter = max(0, min(bx + bw, ux + uw) - max(bx, ux)) * max(0, min(by + bh, uy + uh) - max(by, uy))
                union = max(1, bw * bh + uw * uh - inter)
                if (inter / float(union)) > 0.65:
                    dup = True
                    break
            if not dup:
                unique_boxes.append(box)
            if len(unique_boxes) >= 25:
                break

        best_score = -1e9
        best_box: Optional[tuple[int, int, int, int]] = None
        best_n_chars = 0
        best_main_box: Optional[tuple[int, int, int, int]] = None
        best_date_box: Optional[tuple[int, int, int, int]] = None
        best_has_date = False
        best_seg_h = 0

        for x, y, w, h in unique_boxes:
            tx, ty = int(w * 0.03), int(h * 0.03)
            cand = img_bgr[max(0, y + ty):min(H, y + h - ty), max(0, x + tx):min(W, x + w - tx)]
            if cand.size == 0:
                continue
            cand_gray = cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY) if len(cand.shape) == 3 else cand
            pure_white_ratio = float(np.mean(cand_gray >= 250))

            cand_up = _upscale_to_height(cand, target_h=140)
            c_boxes, c_main_box, has_date, c_date_box, _ = segment_plate(cand_up, roi_top_ratio=0.75)
            n_chars = len(c_boxes)
            cH, cW = cand_up.shape[:2]
            if n_chars >= 3:
                span_w = (max(b[0] + b[2] for b in c_boxes) - min(b[0] for b in c_boxes)) / float(cW)
                hs = [b[3] for b in c_boxes]
                uniform = 1.0 / (1.0 + float(np.std(hs)) / (float(np.mean(hs)) + 1e-5))
                score = min(n_chars, 9) * 3.2 + span_w * 5.0 + uniform * 4.0 + (6.0 if 5 <= n_chars <= 9 else 0.0)
            else:
                score = -5.0

            if has_date:
                score += 8.0
            if pure_white_ratio > 0.42 and not has_date:
                score -= 18.0
            # Penalti jika karakter baris utama terpotong menempel tepi atas/bawah kandidat
            # (ciri khas sub-crop yang memotong sebagian karakter, bukan kotak plat utuh).
            if c_main_box is not None:
                if c_main_box[1] <= 1:
                    score -= 10.0
                if c_main_box[3] >= cH - 1 and not has_date:
                    score -= 6.0

            cx, cy = x + w / 2.0, y + h / 2.0
            dist_center = abs(cx - W / 2.0) / float(W)
            score += (1.0 - dist_center) * 2.0
            if H > W:
                score += 2.0 if cy >= H * 0.30 else -3.0
            else:
                score += 1.0 if cy >= H * 0.30 else -1.0

            if score > best_score:
                best_score = score
                best_box = (x, y, w, h)
                best_n_chars = n_chars
                best_main_box = c_main_box
                best_date_box = c_date_box
                best_has_date = has_date
                best_seg_h = cH

        if best_box is None or best_n_chars < 3 or best_score <= 0:
            return None

        x, y, w, h = best_box
        trim_x, trim_y = int(w * 0.04), int(h * 0.04)
        x1 = max(0, x + trim_x)
        y1 = max(0, y + trim_y)
        x2 = min(W, x + w - trim_x)
        y2 = min(H, y + h - trim_y)

        # Trim bottom month/year row if detected
        if best_has_date and best_main_box is not None and best_seg_h > 0:
            crop_h = y2 - y1
            scale_y = crop_h / float(best_seg_h)
            main_y1 = int(round(best_main_box[1] * scale_y))
            main_y2 = int(round(best_main_box[3] * scale_y))
            main_h = max(1, main_y2 - main_y1)
            top_y = max(0, main_y1 - max(6, int(round(main_h * 0.28))))
            if best_date_box is not None:
                date_y1 = int(round(best_date_box[1] * scale_y))
                bot_y = min(crop_h, (main_y2 + date_y1) // 2) if date_y1 > main_y2 else min(crop_h, main_y2 + max(4, int(round(main_h * 0.15))))
            else:
                bot_y = min(crop_h, main_y2 + max(4, int(round(main_h * 0.18))))
            if bot_y - top_y >= max(12, int(crop_h * 0.30)):
                return (x1, y1 + top_y, x2, y1 + bot_y)

        return (x1, y1, x2, y2)
