"""
vision_engine.py — Engine Deteksi Wajah (YuNet + YOLO), Pengenalan Wajah (SFace),
dan Deteksi + OCR Plat Nomor Indonesia (EasyOCR)
"""

from __future__ import annotations

import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

from face_preprocess import adaptive_face_lighting, apply_face_segmentation, tighten_face_bbox

from .config import (
    FACE_YOLO_PATH,
    FACE_YOLO_PT_FALLBACK,
    MODELS_DIR,
    OCR_RESNET_PATH,
    PLATE_YOLO_PATH,
    SFACE_PATH,
    YUNET_PATH,
)
from .plate_ocr import PlateResNetOCR


_LETTER_MAP = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
_DIGIT_MAP = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8", "T": "7"}

_EXPIRY_RE = re.compile(r"^\d{2}[\s./-]\d{2}$")

_YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
_SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"


def _ensure_model(path: Path, url: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"[INFO] Mengunduh model {path.name}...")
        urllib.request.urlretrieve(url, path)
    return path


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Overlap containment ratio (inter / min_area) untuk membuang teks OCR di dalam area wajah."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / min(area_a, area_b)


def _standard_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Standard Jaccard IoU (inter / union) agar kotak palsu besar tidak membajak wajah kecil."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    union = max(1e-6, area_a + area_b - inter)
    return inter / union


def _to_letters(s: str) -> tuple[str, int] | None:
    out = []
    subs = 0
    for ch in s:
        if "A" <= ch <= "Z":
            out.append(ch)
        elif ch in _LETTER_MAP:
            out.append(_LETTER_MAP[ch])
            subs += 1
        else:
            return None
    return "".join(out), subs


def _to_digits(s: str) -> tuple[str, int] | None:
    out = []
    subs = 0
    for ch in s:
        if "0" <= ch <= "9":
            out.append(ch)
        elif ch in _DIGIT_MAP:
            out.append(_DIGIT_MAP[ch])
            subs += 1
        else:
            return None
    return "".join(out), subs


def normalize_indonesian_plate(raw_text: str) -> Optional[str]:
    """
    Mencoba menormalkan string kandidat plat nomor Indonesia (mis. 'B 4821 SKA', 'P 1234 XY', 'D 3920 KL').
    Mengembalikan string plat terformat jika valid, atau None jika tidak cocok pola plat.
    """
    cleaned = re.sub(r"[^A-Z0-9.\s/-]", "", raw_text.upper()).strip()
    if not cleaned or _EXPIRY_RE.match(cleaned):
        return None

    # Buang bagian tanggal pajak di belakang jika ikut terbaca (mis. "B 4821 SKA 08.28")
    cleaned = re.sub(r"\b\d{2}[./-]\d{2}\b", "", cleaned).strip()
    compact = re.sub(r"[^A-Z0-9]", "", cleaned)
    if len(compact) < 4 or len(compact) > 9:
        return None

    best_score: float = -1e9
    best_plate: Optional[str] = None

    n = len(compact)
    for p_len in (1, 2):
        for d_len in (1, 2, 3, 4):
            s_len = n - p_len - d_len
            if s_len < 1 or s_len > 3:
                continue
            p_raw = compact[:p_len]
            d_raw = compact[p_len : p_len + d_len]
            s_raw = compact[p_len + d_len :]

            p_res = _to_letters(p_raw)
            d_res = _to_digits(d_raw)
            s_res = _to_letters(s_raw)
            if p_res is None or d_res is None or s_res is None:
                continue

            prefix, sub_p = p_res
            digits, sub_d = d_res
            suffix, sub_s = s_res
            if digits.startswith("0") and len(digits) > 1:
                continue

            total_subs = sub_p + sub_d + sub_s
            max_subs = 2 if n <= 5 else 3
            if total_subs > max_subs:
                continue

            score = 10.0 - total_subs * 3.0
            if 2 <= d_len <= 4:
                score += 2.0
            if 1 <= s_len <= 3:
                score += 1.5
            if score > best_score:
                best_score = score
                best_plate = f"{prefix} {digits} {suffix}"

    return best_plate


def parse_indonesian_plate(
    ocr_results: list[tuple[Any, str, float]],
    face_boxes_px: list[tuple[float, float, float, float]],
    img_w: int,
    img_h: int,
) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """
    Memfilter hasil EasyOCR terhadap overlap wajah dan tanggal pajak, menggabungkan
    token sebaris jika terpisah, lalu memilih kandidat plat Indonesia terbaik.
    """
    candidates: list[dict[str, Any]] = []
    for pts, text, conf in ocr_results:
        if conf < 0.15:
            continue
        txt = re.sub(r"[^A-Z0-9.\s/-]", "", str(text).upper()).strip()
        if not txt or _EXPIRY_RE.match(txt):
            continue

        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x1, y1, x2, y2 = max(0.0, min(xs)), max(0.0, min(ys)), min(float(img_w), max(xs)), min(float(img_h), max(ys))
        if (x2 - x1) < 8 or (y2 - y1) < 6:
            continue

        # Abaikan teks yang tumpang tindih dengan bounding box wajah
        if any(_box_iou((x1, y1, x2, y2), fb) > 0.25 for fb in face_boxes_px):
            continue

        candidates.append(
            {
                "text": txt,
                "conf": float(conf),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "cy": 0.5 * (y1 + y2),
                "h": y2 - y1,
            }
        )

    if not candidates:
        return None, None

    best_plate: Optional[str] = None
    best_meta: Optional[dict[str, Any]] = None
    best_rank = -1.0

    def _consider(text_val: str, conf_val: float, box: tuple[float, float, float, float], bonus: float = 0.0) -> None:
        nonlocal best_plate, best_meta, best_rank
        plate = normalize_indonesian_plate(text_val)
        if not plate:
            return
        rank = conf_val + bonus
        if rank > best_rank:
            best_rank = rank
            best_plate = plate
            x1, y1, x2, y2 = box
            best_meta = {
                "label": "plate",
                "confidence": round(min(1.0, max(0.0, conf_val)), 2),
                "x1": round(x1 / img_w, 4),
                "y1": round(y1 / img_h, 4),
                "x2": round(x2 / img_w, 4),
                "y2": round(y2 / img_h, 4),
            }

    # 1. Evaluasi per box tunggal
    for c in candidates:
        _consider(c["text"], c["conf"], (c["x1"], c["y1"], c["x2"], c["y2"]), bonus=0.05)

    # 2. Gabungkan token yang sejajar secara horizontal (misal 'B' + '4821' + 'SKA')
    sorted_c = sorted(candidates, key=lambda item: (item["cy"], item["x1"]))
    rows: list[list[dict[str, Any]]] = []
    for c in sorted_c:
        placed = False
        for row in rows:
            avg_cy = sum(it["cy"] for it in row) / len(row)
            avg_h = sum(it["h"] for it in row) / len(row)
            if abs(c["cy"] - avg_cy) <= max(14.0, 0.9 * max(c["h"], avg_h)):
                row.append(c)
                placed = True
                break
        if not placed:
            rows.append([c])

    for row in rows:
        if len(row) < 2:
            continue
        row.sort(key=lambda it: it["x1"])
        joined = " ".join(it["text"] for it in row)
        avg_conf = sum(it["conf"] for it in row) / len(row)
        bx1 = min(it["x1"] for it in row)
        by1 = min(it["y1"] for it in row)
        bx2 = max(it["x2"] for it in row)
        by2 = max(it["y2"] for it in row)
        _consider(joined, avg_conf, (bx1, by1, bx2, by2), bonus=0.15)

    return best_plate, best_meta


class VisionEngine:
    """Engine terpadu untuk deteksi wajah terverifikasi landmark, pengenalan SFace, dan OCR plat nomor."""

    YUNET_MAIN_SCORE = 0.62
    YUNET_ROI_SCORE = 0.58
    YUNET_LOW_SCORE = 0.35
    YOLO_PREDICT_CONF = 0.40
    YOLO_ACCEPT_CONF = 0.55
    YOLO_ROI_CONF = 0.50
    YOLO_MASKED_CONF = 0.65
    MIN_FACE_SIZE_PX = 20
    MIN_FACE_ASPECT = 0.45
    MAX_FACE_ASPECT = 1.65
    FACE_MATCH_IOU = 0.30
    ROI_MATCH_IOU = 0.25

    def __init__(self) -> None:
        self._infer_lock = threading.RLock()
        self.yunet = None
        self.yunet_roi = None
        self.yunet_low = None
        self.sface = None
        self.yolo_model: Optional[YOLO] = None
        self.face_yolo_model: Optional[YOLO] = None
        self.plate_yolo_model: Optional[YOLO] = None
        self.face_model_name: str = "YuNet"
        self.plate_model_name: str = "EasyOCR"
        self.yolo_has_plate_class = False
        self.yolo_has_face_class = False
        self.plate_resnet_ocr: Optional[PlateResNetOCR] = None
        self.ocr_reader: Optional[easyocr.Reader] = None
        self.loaded = False

    def load(self) -> None:
        with self._infer_lock:
            if self.loaded:
                return
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            yunet_file = _ensure_model(YUNET_PATH, _YUNET_URL)
            sface_file = _ensure_model(SFACE_PATH, _SFACE_URL)

            self.yunet = cv2.FaceDetectorYN.create(
                str(yunet_file), "", (320, 320), score_threshold=self.YUNET_MAIN_SCORE
            )
            self.yunet_roi = cv2.FaceDetectorYN.create(
                str(yunet_file), "", (320, 320), score_threshold=self.YUNET_ROI_SCORE
            )
            self.yunet_low = cv2.FaceDetectorYN.create(
                str(yunet_file), "", (320, 320), score_threshold=self.YUNET_LOW_SCORE
            )
            self.sface = cv2.FaceRecognizerSF.create(str(sface_file), "")

            # Muat model YOLO wajah (prioritas face_best.onnx, fallback best_overall.pt / best.pt)
            # serta model YOLO plat bila tersedia, tanpa saling menimpa.
            loaded_models: dict[Path, YOLO] = {}
            face_candidates = [FACE_YOLO_PATH]
            if FACE_YOLO_PT_FALLBACK != FACE_YOLO_PATH:
                face_candidates.append(FACE_YOLO_PT_FALLBACK)

            for cand in face_candidates:
                if not cand.exists() or cand in loaded_models:
                    continue
                try:
                    m = YOLO(str(cand), task="detect")
                    # Warmup sekaligus memastikan sesi ONNX/PyTorch valid
                    m.predict(np.zeros((320, 320, 3), dtype=np.uint8), conf=0.5, imgsz=320, verbose=False)
                    loaded_models[cand] = m
                    break
                except Exception as exc:
                    print(f"[WARN] Gagal memuat model wajah {cand.name}: {exc}")

            if PLATE_YOLO_PATH.exists() and PLATE_YOLO_PATH not in loaded_models:
                try:
                    mp = YOLO(str(PLATE_YOLO_PATH), task="detect")
                    mp.predict(np.zeros((320, 320, 3), dtype=np.uint8), conf=0.5, imgsz=320, verbose=False)
                    loaded_models[PLATE_YOLO_PATH] = mp
                except Exception as exc:
                    print(f"[WARN] Gagal memuat model plat {PLATE_YOLO_PATH.name}: {exc}")

            for path_key, m in loaded_models.items():
                names = [str(v).lower() for v in m.names.values()]
                has_plate = any("plate" in n or "plat" in n for n in names)
                has_face = any("face" in n or "wajah" in n for n in names)
                if has_plate and self.plate_yolo_model is None:
                    self.plate_yolo_model = m
                    self.yolo_has_plate_class = True
                    self.plate_model_name = f"{path_key.name} + EasyOCR"
                if has_face and self.face_yolo_model is None:
                    self.face_yolo_model = m
                    self.yolo_has_face_class = True
                    self.face_model_name = f"{path_key.name} (YOLO26n) + YuNet"

            self.yolo_model = self.face_yolo_model or self.plate_yolo_model
            loaded_names = ", ".join(p.name for p in loaded_models) or "None"

            self.ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            if OCR_RESNET_PATH.exists():
                self.plate_resnet_ocr = PlateResNetOCR(OCR_RESNET_PATH)
                if "ResNetOCR" not in self.plate_model_name:
                    self.plate_model_name = f"{self.plate_model_name} + ResNetOCR"
            self.loaded = True
            print(
                f"[VisionEngine] Loaded | Face={self.face_model_name} | SFace=OK | "
                f"Plate={self.plate_model_name} | ResNetOCR={self.plate_resnet_ocr is not None} | YOLO={loaded_names}"
            )

    def status_flags(self) -> dict[str, bool]:
        return {
            "yunet": self.yunet is not None,
            "sface": self.sface is not None,
            "yolo": self.yolo_model is not None,
            "face_yolo": self.face_yolo_model is not None,
            "plate_yolo": self.plate_yolo_model is not None,
            "plate_resnet_ocr": self.plate_resnet_ocr is not None,
            "easyocr": self.ocr_reader is not None,
        }

    def model_details(self) -> dict[str, str]:
        return {
            "face_detector": self.face_model_name,
            "face_recognizer": "SFace (128-D)" if self.sface is not None else "None",
            "plate_detector": self.plate_model_name,
        }

    @staticmethod
    def _is_lower_face_covered_box(img_bgr: np.ndarray, box_xyxy: tuple[float, float, float, float]) -> bool:
        """
        Mendeteksi apakah area hidung-mulut wajah tertutup masker/kain pada citra berwarna (RGB):
        dahi/pipi atas terlihat kulit, sedangkan area hidung-mulut tidak menunjukkan kulit dan warnanya kontras.
        """
        h, w = img_bgr.shape[:2]
        bx1, by1, bx2, by2 = box_xyxy
        fw, fh = bx2 - bx1, by2 - by1
        if fw < 36 or fh < 36:
            return False
        x1, y1 = max(0, int(round(bx1))), max(0, int(round(by1)))
        x2, y2 = min(w, int(round(bx2))), min(h, int(round(by2)))
        roi = img_bgr[y1:y2, x1:x2]
        if roi.shape[0] < 32 or roi.shape[1] < 32:
            return False

        # Lewati pemeriksaan warna kulit jika citra grayscale (seperti benchmark grayscale)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        if float(hsv[:, :, 1].mean()) < 12.0:
            return False

        rh, rw = roi.shape[:2]
        upper = roi[int(rh * 0.14) : int(rh * 0.48), int(rw * 0.18) : int(rw * 0.82)]
        lower = roi[int(rh * 0.54) : int(rh * 0.92), int(rw * 0.20) : int(rw * 0.80)]
        if upper.size == 0 or lower.size == 0:
            return False

        def skin_ratio(patch: np.ndarray) -> float:
            ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
            m = cv2.inRange(ycrcb, np.array([20, 128, 72], np.uint8), np.array([255, 178, 132], np.uint8))
            return float((m > 0).mean())

        up_skin = skin_ratio(upper)
        lo_skin = skin_ratio(lower)
        up_lab = cv2.cvtColor(upper, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(axis=0)
        lo_lab = cv2.cvtColor(lower, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(axis=0)
        chroma_dist = float(np.linalg.norm(up_lab[1:] - lo_lab[1:]))
        return up_skin >= 0.45 and lo_skin < 0.12 and chroma_dist >= 14.0

    @classmethod
    def _is_lower_face_covered(cls, img_bgr: np.ndarray, yunet_row: np.ndarray) -> bool:
        fx, fy, fw, fh = (float(v) for v in yunet_row[:4])
        return cls._is_lower_face_covered_box(img_bgr, (fx, fy, fx + fw, fy + fh))

    @classmethod
    def _is_plausible_face_box(cls, box_xyxy: tuple[float, float, float, float]) -> bool:
        x1, y1, x2, y2 = box_xyxy
        bw = x2 - x1
        bh = y2 - y1
        if bw < cls.MIN_FACE_SIZE_PX or bh < cls.MIN_FACE_SIZE_PX:
            return False
        aspect = bw / max(bh, 1e-6)
        return cls.MIN_FACE_ASPECT <= aspect <= cls.MAX_FACE_ASPECT

    @classmethod
    def _is_valid_face_landmarks(cls, row: np.ndarray, img_w: int, img_h: int) -> bool:
        """
        Verifikasi anatomis 5 landmark YuNet (mata kanan, mata kiri, hidung, mulut kanan, mulut kiri)
        agar tangan, jari, lengan, atau objek berkulit tidak pernah lolos sebagai wajah.
        """
        arr = np.asarray(row, dtype=np.float32).ravel()
        if arr.size < 15 or not np.all(np.isfinite(arr[:15])):
            return False
        fx, fy, fw, fh = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
        if not cls._is_plausible_face_box((fx, fy, fx + fw, fy + fh)):
            return False

        lm = arr[4:14].reshape(5, 2)
        re, le, nose, rm, lm_pt = lm[0], lm[1], lm[2], lm[3], lm[4]

        # Semua landmark harus berada di dalam kotak wajah (+margin 15%) dan batas gambar
        pad_x = 0.15 * fw
        pad_y = 0.15 * fh
        for px, py in lm:
            if px < -2.0 or px > img_w + 2.0 or py < -2.0 or py > img_h + 2.0:
                return False
            if px < (fx - pad_x) or px > (fx + fw + pad_x):
                return False
            if py < (fy - pad_y) or py > (fy + fh + pad_y):
                return False

        # Mata kiri (sisi kanan gambar) harus berada di kanan mata kanan, jarak mata proporsional
        inter_ocular = float(np.linalg.norm(le - re))
        if inter_ocular < 5.0 or not (0.15 * fw <= inter_ocular <= 0.85 * fw):
            return False
        if float(le[0] - re[0]) < 0.12 * fw:
            return False
        if abs(float(le[1] - re[1])) > 0.65 * inter_ocular:
            return False

        # Lebar mulut & urutan sudut mulut
        mouth_w = float(np.linalg.norm(lm_pt - rm))
        if float(lm_pt[0] - rm[0]) < 0.10 * fw or not (0.14 * fw <= mouth_w <= 0.85 * fw):
            return False

        # Urutan vertikal anatomis wajah: mata di atas hidung, hidung di atas mulut
        eye_mid_y = 0.5 * (float(re[1]) + float(le[1]))
        mouth_mid_y = 0.5 * (float(rm[1]) + float(lm_pt[1]))
        nose_x, nose_y = float(nose[0]), float(nose[1])
        if nose_y <= eye_mid_y + 0.03 * fh:
            return False
        if mouth_mid_y <= nose_y + 0.03 * fh:
            return False
        eye_mouth_dy = mouth_mid_y - eye_mid_y
        if not (0.18 * fh <= eye_mouth_dy <= 0.78 * fh):
            return False
        if not (fx + 0.08 * fw <= nose_x <= fx + 0.92 * fw):
            return False

        return True

    def _verify_yolo_box_with_yunet_roi(
        self,
        work_img: np.ndarray,
        yolo_box: tuple[float, float, float, float],
    ) -> Optional[np.ndarray]:
        """
        Verifikasi tahap-2: crop & perbesar ROI sekitar kandidat YOLO26n lalu uji dengan YuNet.
        Menyelamatkan wajah asli yang kecil/jauh/di bawah helm, sekaligus menolak 100% tangan/kulit.
        """
        detector = self.yunet_roi or self.yunet
        if detector is None:
            return None

        h, w = work_img.shape[:2]
        x1, y1, x2, y2 = yolo_box
        bw, bh = x2 - x1, y2 - y1
        pad_x = 0.30 * bw
        pad_y = 0.30 * bh
        rx1 = max(0, int(round(x1 - pad_x)))
        ry1 = max(0, int(round(y1 - pad_y)))
        rx2 = min(w, int(round(x2 + pad_x)))
        ry2 = min(h, int(round(y2 + pad_y)))
        roi_w, roi_h = rx2 - rx1, ry2 - ry1
        if roi_w < 24 or roi_h < 24:
            return None

        roi = work_img[ry1:ry2, rx1:rx2]
        min_side = min(roi_w, roi_h)
        scale = min(3.0, 160.0 / min_side) if min_side < 160 else 1.0
        if scale > 1.02:
            up_w = int(round(roi_w * scale))
            up_h = int(round(roi_h * scale))
            roi_in = cv2.resize(roi, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        else:
            scale = 1.0
            up_w, up_h = roi_w, roi_h
            roi_in = roi

        detector.setInputSize((up_w, up_h))
        _, dets = detector.detect(roi_in)
        if dets is None or len(dets) == 0:
            return None

        best_row: Optional[np.ndarray] = None
        best_rank = -1.0
        for d in dets:
            score = float(d[14])
            if score < self.YUNET_ROI_SCORE:
                continue
            mapped = np.asarray(d, dtype=np.float32).copy()
            mapped[0] = rx1 + float(d[0]) / scale
            mapped[1] = ry1 + float(d[1]) / scale
            mapped[2] = float(d[2]) / scale
            mapped[3] = float(d[3]) / scale
            for k in range(5):
                mapped[4 + 2 * k] = rx1 + float(d[4 + 2 * k]) / scale
                mapped[5 + 2 * k] = ry1 + float(d[5 + 2 * k]) / scale

            if not self._is_valid_face_landmarks(mapped, w, h):
                continue
            mx1, my1 = float(mapped[0]), float(mapped[1])
            mx2, my2 = mx1 + float(mapped[2]), my1 + float(mapped[3])
            mcx, mcy = 0.5 * (mx1 + mx2), 0.5 * (my1 + my2)
            if not (x1 <= mcx <= x2 and y1 <= mcy <= y2):
                continue
            iou = _standard_iou(yolo_box, (mx1, my1, mx2, my2))
            if iou < self.ROI_MATCH_IOU:
                continue
            rank = score * iou
            if rank > best_rank:
                best_rank = rank
                best_row = mapped

        return best_row

    def _verify_yunet_box_with_yolo_roi(
        self,
        work_img: np.ndarray,
        yunet_box: tuple[float, float, float, float],
        face_yolo: YOLO,
    ) -> Optional[float]:
        """
        Verifikasi simetris tahap-2: saat YuNet mendeteksi kandidat tetapi YOLO26n full-frame tidak,
        uji ulang crop ROI (+45% padding) dengan YOLO26n. Menolak pareidolia lampu/gril/bodi motor,
        namun tetap menyelamatkan wajah manusia asli yang kecil atau jauh.
        """
        h, w = work_img.shape[:2]
        x1, y1, x2, y2 = yunet_box
        bw, bh = x2 - x1, y2 - y1
        pad_x = 0.45 * bw
        pad_y = 0.45 * bh
        rx1 = max(0, int(round(x1 - pad_x)))
        ry1 = max(0, int(round(y1 - pad_y)))
        rx2 = min(w, int(round(x2 + pad_x)))
        ry2 = min(h, int(round(y2 + pad_y)))
        if (rx2 - rx1) < 24 or (ry2 - ry1) < 24:
            return None

        roi = work_img[ry1:ry2, rx1:rx2]
        preds = face_yolo.predict(roi, conf=self.YOLO_ROI_CONF, imgsz=640, verbose=False)[0]
        best_conf: Optional[float] = None
        for box in preds.boxes:
            cls_id = int(box.cls[0])
            cls_name = str(face_yolo.names.get(cls_id, "")).lower()
            if "face" not in cls_name and "wajah" not in cls_name:
                continue
            conf = float(box.conf[0])
            bx1, by1, bx2, by2 = (float(v) for v in box.xyxy[0].tolist())
            mapped_box = (rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2)
            if _standard_iou(yunet_box, mapped_box) >= self.ROI_MATCH_IOU:
                if best_conf is None or conf > best_conf:
                    best_conf = conf
        return best_conf

    def _detect_faces_internal(
        self, img_bgr: np.ndarray
    ) -> tuple[np.ndarray, list[dict[str, Any]], list[tuple[float, float, float, float]], Optional[np.ndarray], bool]:
        """
        Deteksi wajah 2-tahap anti false-positive (tangan/lengan/kulit ditolak):
          1. YOLO26n mengusulkan kandidat wajah (bagus pada kondisi gelap/helm),
             WAJIB diverifikasi 5 titik landmark anatomis YuNet (full-frame atau ROI-crop)
             dengan pencocokan 1-ke-1 menggunakan standard IoU.
          2. Fallback ke YuNet utama tervalidasi landmark bila YOLO tidak menemukan wajah.
          3. Deteksi lemah (`yunet_low`) tidak pernah meloloskan kotak wajah; hanya dipakai
             untuk penanda `obscured_face` (wajah tertutup masker/visor).
        """
        work_img, _ = adaptive_face_lighting(img_bgr)
        h, w = work_img.shape[:2]

        obscured_face = False
        verified_candidates: list[tuple[float, float, tuple[float, float, float, float], np.ndarray]] = []

        valid_yunet_rows: list[np.ndarray] = []
        weak_rows: list[np.ndarray] = []
        with self._infer_lock:
            self.yunet.setInputSize((w, h))
            _, raw_faces = self.yunet.detect(work_img)
            if raw_faces is not None and len(raw_faces) > 0:
                for row in raw_faces:
                    if float(row[14]) >= self.YUNET_MAIN_SCORE and self._is_valid_face_landmarks(row, w, h):
                        valid_yunet_rows.append(np.asarray(row, dtype=np.float32))
            elif self.yunet_low is not None:
                self.yunet_low.setInputSize((w, h))
                _, weak_faces = self.yunet_low.detect(work_img)
                if weak_faces is not None and len(weak_faces) > 0:
                    for row in weak_faces:
                        arr = np.asarray(row, dtype=np.float32).ravel()
                        if arr.size < 15 or not np.all(np.isfinite(arr[:15])):
                            continue
                        rx, ry, rw, rh = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
                        if not self._is_plausible_face_box((rx, ry, rx + rw, ry + rh)):
                            continue
                        # Pastikan kandidat lemah tetap punya indikasi mata di atas mulut (bukan noise tangan)
                        lm = arr[4:14].reshape(5, 2)
                        eye_mid_y = 0.5 * (float(lm[0, 1]) + float(lm[1, 1]))
                        mouth_mid_y = 0.5 * (float(lm[3, 1]) + float(lm[4, 1]))
                        if float(np.linalg.norm(lm[1] - lm[0])) >= 4.0 and mouth_mid_y > eye_mid_y:
                            weak_rows.append(arr)

            used_yunet_indices: set[int] = set()

            # 1. Kandidat dari YOLO26n (diurutkan dari confidence tertinggi, wajib verifikasi landmark YuNet)
            face_yolo = self.face_yolo_model or (self.yolo_model if self.yolo_has_face_class else None)
            if face_yolo is not None and self.yolo_has_face_class:
                preds = face_yolo.predict(work_img, conf=self.YOLO_PREDICT_CONF, imgsz=640, verbose=False)[0]
                yolo_proposals: list[tuple[float, tuple[float, float, float, float]]] = []
                for box in preds.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = str(face_yolo.names.get(cls_id, "")).lower()
                    if "face" not in cls_name and "wajah" not in cls_name:
                        continue
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    x1, y1 = max(0.0, x1), max(0.0, y1)
                    x2, y2 = min(float(w), x2), min(float(h), y2)
                    if not self._is_plausible_face_box((x1, y1, x2, y2)):
                        continue
                    yolo_proposals.append((conf, (x1, y1, x2, y2)))

                yolo_proposals.sort(key=lambda item: item[0], reverse=True)

                for conf, ybox in yolo_proposals:
                    x1, y1, x2, y2 = ybox
                    if conf < self.YOLO_ACCEPT_CONF:
                        # Jangan picu alarm masker pada tangan ber-confidence rendah;
                        # hanya tandai tertutup bila tumpang tindih dengan deteksi wajah lemah / pola masker jelas.
                        if self._is_lower_face_covered_box(work_img, ybox) and any(
                            _standard_iou(
                                ybox, (float(wr[0]), float(wr[1]), float(wr[0] + wr[2]), float(wr[1] + wr[3]))
                            )
                            >= 0.25
                            for wr in weak_rows
                        ):
                            obscured_face = True
                        continue

                    # Tahap A: Cocokkan 1-ke-1 dengan YuNet full-frame memakai standard IoU
                    matched_idx: Optional[int] = None
                    matched_row: Optional[np.ndarray] = None
                    best_iou = 0.0
                    for idx, row in enumerate(valid_yunet_rows):
                        if idx in used_yunet_indices:
                            continue
                        rx, ry, rw, rh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        rcx, rcy = rx + 0.5 * rw, ry + 0.5 * rh
                        if not (x1 <= rcx <= x2 and y1 <= rcy <= y2):
                            continue
                        iou = _standard_iou(ybox, (rx, ry, rx + rw, ry + rh))
                        if iou > best_iou:
                            best_iou = iou
                            matched_idx = idx
                            matched_row = row

                    if matched_row is not None and best_iou >= self.FACE_MATCH_IOU and matched_idx is not None:
                        used_yunet_indices.add(matched_idx)
                    else:
                        # Jangan jalankan ROI tahap-2 jika kotak ini hanya menumpang di atas wajah yang sudah terpakai
                        overlaps_claimed = any(
                            _standard_iou(
                                ybox,
                                (
                                    float(valid_yunet_rows[ui][0]),
                                    float(valid_yunet_rows[ui][1]),
                                    float(valid_yunet_rows[ui][0] + valid_yunet_rows[ui][2]),
                                    float(valid_yunet_rows[ui][1] + valid_yunet_rows[ui][3]),
                                ),
                            )
                            >= 0.20
                            for ui in used_yunet_indices
                        )
                        if not overlaps_claimed:
                            # Tahap B: Verifikasi ulang pada crop ROI yang diperbesar dengan YuNet
                            matched_row = self._verify_yolo_box_with_yunet_roi(work_img, ybox)

                    # Tanpa konfirmasi 5 landmark YuNet -> TOLAK (mencegah tangan/lengan/kulit lolos)
                    if matched_row is None:
                        if conf >= self.YOLO_MASKED_CONF and self._is_lower_face_covered_box(work_img, ybox):
                            obscured_face = True
                        continue

                    if self._is_lower_face_covered(work_img, matched_row):
                        obscured_face = True
                        continue

                    mx1, my1 = float(matched_row[0]), float(matched_row[1])
                    mx2, my2 = mx1 + float(matched_row[2]), my1 + float(matched_row[3])
                    tight = tighten_face_bbox((mx1, my1, mx2, my2), matched_row[4:14], w, h, min_size_px=16) or (
                        max(0.0, mx1),
                        max(0.0, my1),
                        min(float(w), mx2),
                        min(float(h), my2),
                    )
                    tx1, ty1, tx2, ty2 = tight
                    area = (tx2 - tx1) * (ty2 - ty1)
                    score = max(conf, float(matched_row[14]))
                    verified_candidates.append((area, score, tight, matched_row))

            # 2. Fallback ke YuNet utama hanya bila YOLO26n tidak tersedia ATAU YOLO26n ROI mengonfirmasi wajah
            if not verified_candidates and not obscured_face and valid_yunet_rows:
                for row in valid_yunet_rows:
                    if self._is_lower_face_covered(work_img, row):
                        obscured_face = True
                        continue
                    fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    ybox = (max(0.0, fx), max(0.0, fy), min(float(w), fx + fw), min(float(h), fy + fh))
                    yolo_roi_conf: Optional[float] = None
                    if face_yolo is not None and self.yolo_has_face_class:
                        yolo_roi_conf = self._verify_yunet_box_with_yolo_roi(work_img, ybox, face_yolo)
                        if yolo_roi_conf is None:
                            # Tolak pareidolia YuNet pada lampu depan/gril motor saat YOLO26n tidak melihat wajah
                            continue
                    score = max(float(row[14]), yolo_roi_conf or 0.0)
                    tight = tighten_face_bbox(ybox, row[4:14], w, h, min_size_px=16) or ybox
                    tx1, ty1, tx2, ty2 = tight
                    area = (tx2 - tx1) * (ty2 - ty1)
                    verified_candidates.append((area, score, tight, row))

        # Urutkan wajah terbesar di indeks 0 & deduplikasi kotak tumpang tindih (NMS)
        verified_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        face_boxes_out: list[dict[str, Any]] = []
        face_boxes_px: list[tuple[float, float, float, float]] = []
        best_yunet_row: Optional[np.ndarray] = None

        for _, score, tight, row in verified_candidates:
            if any(_standard_iou(tight, prev) > 0.40 or _box_iou(tight, prev) > 0.65 for prev in face_boxes_px):
                continue
            tx1, ty1, tx2, ty2 = tight
            if best_yunet_row is None:
                best_yunet_row = row
            face_boxes_px.append(tight)
            face_boxes_out.append(
                {
                    "label": "face",
                    "confidence": round(min(1.0, max(0.0, score)), 2),
                    "x1": round(tx1 / w, 4),
                    "y1": round(ty1 / h, 4),
                    "x2": round(tx2 / w, 4),
                    "y2": round(ty2 / h, 4),
                }
            )

        if not face_boxes_out and weak_rows:
            obscured_face = True

        return work_img, face_boxes_out, face_boxes_px, best_yunet_row, obscured_face

    def _detect_plate_internal(
        self,
        plate_img_bgr: np.ndarray,
        face_boxes_px: Optional[list[tuple[float, float, float, float]]] = None,
        fast_mode: bool = False,
    ) -> tuple[Optional[str], Optional[dict[str, Any]]]:
        """Deteksi dan OCR plat dari citra BGR asli (terpisah dari pipeline/lighting wajah)."""
        h, w = plate_img_bgr.shape[:2]

        # Jika model YOLO memiliki kelas plate khusus, prioritaskan crop dari YOLO plate
        plate_yolo = self.plate_yolo_model or (self.yolo_model if self.yolo_has_plate_class else None)
        if plate_yolo is not None and self.yolo_has_plate_class:
            with self._infer_lock:
                preds = plate_yolo.predict(plate_img_bgr, conf=0.40, imgsz=640, verbose=False)[0]
            for box in preds.boxes:
                cls_id = int(box.cls[0])
                cls_name = str(plate_yolo.names.get(cls_id, "")).lower()
                if "plate" not in cls_name and "plat" not in cls_name:
                    continue
                x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 + 10 and y2 > y1 + 6:
                    crop = plate_img_bgr[y1:y2, x1:x2]
                    plate_text: Optional[str] = None
                    if self.plate_resnet_ocr is not None:
                        raw_txt, _ = self.plate_resnet_ocr.read_plate_crop(crop)
                        if raw_txt:
                            plate_text = normalize_indonesian_plate(raw_txt)
                    if not plate_text:
                        with self._infer_lock:
                            res = self.ocr_reader.readtext(crop, detail=1)
                        plate_text, _ = parse_indonesian_plate(res, [], crop.shape[1], crop.shape[0])
                    if plate_text:
                        return plate_text, {
                            "label": "plate",
                            "confidence": round(float(box.conf[0]), 2),
                            "x1": round(x1 / w, 4),
                            "y1": round(y1 / h, 4),
                            "x2": round(x2 / w, 4),
                            "y2": round(y2 / h, 4),
                        }

        if self.plate_resnet_ocr is not None:
            pbox = self.plate_resnet_ocr.detect_plate_box(plate_img_bgr, face_boxes_px=None)
            if pbox is not None:
                px1, py1, px2, py2 = pbox
                crop = plate_img_bgr[py1:py2, px1:px2]
                raw_txt, resnet_conf = self.plate_resnet_ocr.read_plate_crop(crop)
                plate_text = normalize_indonesian_plate(raw_txt) if raw_txt else None
                if plate_text:
                    return plate_text, {
                        "label": "plate",
                        "confidence": round(min(1.0, max(0.0, resnet_conf)), 2),
                        "x1": round(px1 / w, 4),
                        "y1": round(py1 / h, 4),
                        "x2": round(px2 / w, 4),
                        "y2": round(py2 / h, 4),
                    }

        canvas = 640 if fast_mode else 960
        with self._infer_lock:
            ocr_res = self.ocr_reader.readtext(
                plate_img_bgr,
                detail=1,
                canvas_size=canvas,
                mag_ratio=1.0 if fast_mode else 1.2,
                paragraph=False,
            )
        return parse_indonesian_plate(ocr_res, face_boxes_px or [], w, h)

    def extract_face_embedding(
        self,
        work_img: np.ndarray,
        yunet_row: Optional[np.ndarray],
        fallback_box: Optional[tuple[float, float, float, float]] = None,
        *,
        allow_unaligned_fallback: bool = False,
    ) -> Optional[list[float]]:
        """
        Menerapkan segmentasi fokus wajah agar background tidak memengaruhi fitur biometrik,
        lalu mengekstrak vektor embedding 128-D ter-normalisasi L2 via OpenCV SFace.
        Secara default menolak ekstraksi tanpa landmark YuNet agar tangan/objek non-wajah
        tidak pernah menghasilkan embedding biometrik palsu.
        """
        with self._infer_lock:
            feat = None
            if yunet_row is not None:
                try:
                    seg_img = apply_face_segmentation(work_img, [yunet_row], bg_keep_alpha=0.15)
                    aligned = self.sface.alignCrop(seg_img, yunet_row)
                    feat = self.sface.feature(aligned).ravel().astype(np.float32)
                except Exception:
                    feat = None
            if feat is None and allow_unaligned_fallback and fallback_box is not None:
                x1, y1, x2, y2 = (int(round(v)) for v in fallback_box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(work_img.shape[1], x2), min(work_img.shape[0], y2)
                if x2 <= x1 + 10 or y2 <= y1 + 10:
                    return None
                crop = cv2.resize(work_img[y1:y2, x1:x2], (112, 112), interpolation=cv2.INTER_AREA)
                feat = self.sface.feature(crop).ravel().astype(np.float32)
            if feat is None:
                return None

        norm = float(np.linalg.norm(feat))
        if norm < 1e-6:
            return None
        return (feat / norm).tolist()

    @staticmethod
    def compare_embeddings(emb_a: list[float], emb_b: list[float]) -> float:
        va = np.asarray(emb_a, dtype=np.float32)
        vb = np.asarray(emb_b, dtype=np.float32)
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        return float(np.dot(va / na, vb / nb))

    def detect_frame_presence(self, img_bgr: np.ndarray) -> dict[str, Any]:
        """Pengecekan cepat frame kamera untuk auto-capture ketika wajah & plat sama-sama terlihat."""
        self.load()
        t0 = time.perf_counter()

        h, w = img_bgr.shape[:2]
        if max(h, w) > 640:
            scale = 640.0 / max(h, w)
            face_input = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            face_input = img_bgr

        if max(h, w) > 1280:
            scale_p = 1280.0 / max(h, w)
            plate_input = cv2.resize(img_bgr, (int(round(w * scale_p)), int(round(h * scale_p))), interpolation=cv2.INTER_AREA)
        else:
            plate_input = img_bgr

        with self._infer_lock:
            _, face_boxes, _, _, obscured_face = self._detect_faces_internal(face_input)
            plate_candidate, plate_box = self._detect_plate_internal(plate_input, None, fast_mode=True)

        face_ok = len(face_boxes) > 0
        plate_ok = plate_candidate is not None and plate_box is not None
        face_covered = bool((not face_ok) and (obscured_face or plate_ok))
        ready = face_ok and plate_ok

        boxes = list(face_boxes)
        if plate_box is not None:
            boxes.append(plate_box)

        if ready:
            msg = f"Wajah & plat ({plate_candidate}) terdeteksi! Mengambil foto otomatis..."
        elif face_covered:
            msg = "Wajah anda tertutup, mohon untuk diperlihatkan wajahnya."
        elif face_ok:
            msg = "Wajah terlihat. Arahkan plat nomor ke dalam bingkai..."
        else:
            msg = "Mencari wajah pengendara dan plat nomor..."

        return {
            "face_detected": face_ok,
            "face_covered": face_covered,
            "plate_detected": plate_ok,
            "ready_to_capture": ready,
            "plate_candidate": plate_candidate,
            "boxes": boxes,
            "message": msg,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def analyze_full(self, img_bgr: np.ndarray) -> dict[str, Any]:
        """Analisis lengkap foto hasil auto-capture: bbox wajah, embedding SFace, dan OCR plat."""
        self.load()
        h, w = img_bgr.shape[:2]
        if max(h, w) > 1280:
            scale = 1280.0 / max(h, w)
            target_img = cv2.resize(
                img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA
            )
        else:
            target_img = img_bgr

        with self._infer_lock:
            # Pipeline wajah: memakai adaptive_face_lighting + anti-hand 5-landmark YuNet
            work_img, face_boxes, face_boxes_px, yunet_row, obscured_face = self._detect_faces_internal(target_img)
            # Pipeline plat: memakai citra asli tanpa adaptive_face_lighting dan tanpa filter face_boxes
            plate_number, plate_box = self._detect_plate_internal(target_img, None, fast_mode=False)

            embedding = None
            if face_boxes_px and yunet_row is not None:
                embedding = self.extract_face_embedding(work_img, yunet_row)

        face_ok = len(face_boxes) > 0 and embedding is not None
        plate_ok = plate_number is not None
        face_covered = bool((not face_ok) and (obscured_face or plate_ok))

        boxes = list(face_boxes)
        if plate_box is not None:
            boxes.append(plate_box)

        return {
            "face_detected": face_ok,
            "face_covered": face_covered,
            "plate_detected": plate_ok,
            "plate_number": plate_number,
            "plate_score": plate_box["confidence"] if plate_box else None,
            "face_embedding": embedding,
            "boxes": boxes,
        }
