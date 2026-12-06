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
    is_blur = blur_score < 160.0
    is_dark = brightness < 120.0

    h_denoise = 6 if (is_blur or is_dark) else 3
    clean = cv2.fastNlMeansDenoising(gray, None, h=h_denoise, templateWindowSize=7, searchWindowSize=21)

    if is_dark:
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
        chars: list[str] = []
        confs: list[float] = []
        for x, y, w, h in char_boxes:
            pad = max(2, int(round(0.06 * h)))
            crop = img[max(0, y - pad):min(h_img, y + h + pad), max(0, x - pad):min(w_img, x + w + pad)]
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

    def read_plate_crop(self, plate_img: np.ndarray) -> tuple[Optional[str], float]:
        if plate_img is None or plate_img.size == 0:
            return None, 0.0

        best_text = ""
        best_conf = 0.0
        best_score = -1.0

        for cand_img in (_enhance_plate(plate_img), plate_img):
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

    def detect_plate_box(
        self,
        img_bgr: np.ndarray,
        face_boxes_px: Optional[list[tuple[float, float, float, float]]] = None,
    ) -> Optional[tuple[int, int, int, int]]:
        if img_bgr is None or img_bgr.size == 0:
            return None

        H, W = img_bgr.shape[:2]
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

        raw_boxes: list[tuple[float, tuple[int, int, int, int]]] = []
        for mask in (mask_otsu, mask_hi, mask_edge):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                area_ratio = (w * h) / float(max(1, W * H))
                aspect = w / float(h + 1e-5)
                if area_ratio < 0.003 or area_ratio > 0.35:
                    continue
                if not (1.5 <= aspect <= 5.2) or w < 45 or h < 18:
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
            dup = any(
                (max(0, min(bx + bw, ux + uw) - max(bx, ux)) * max(0, min(by + bh, uy + uh) - max(by, uy)))
                / float(min(bw * bh, uw * uh) + 1e-5)
                > 0.65
                for ux, uy, uw, uh in unique_boxes
            )
            if not dup:
                unique_boxes.append(box)
            if len(unique_boxes) >= 15:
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
                score = min(n_chars, 9) * 3.2 + span_w * 5.0 + uniform * 4.0 + (2.5 if 5 <= n_chars <= 9 else 0.0)
            else:
                score = -5.0

            if has_date:
                score += 8.0
            if pure_white_ratio > 0.42 and not has_date:
                score -= 18.0

            cx, cy = x + w / 2.0, y + h / 2.0
            dist_center = abs(cx - W / 2.0) / float(W)
            score += (1.0 - dist_center) * 2.0
            score += (4.0 if cy > H * 0.52 else -3.0) if H > W else (1.0 if cy > H * 0.35 else -1.0)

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
