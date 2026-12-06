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

from .config import FACE_YOLO_PATH, MODELS_DIR, OCR_RESNET_PATH, PLATE_YOLO_PATH, SFACE_PATH, YUNET_PATH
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
    """Engine terpadu untuk deteksi wajah, ekstraksi embedding SFace, dan OCR plat nomor."""

    def __init__(self) -> None:
        self._infer_lock = threading.RLock()
        self.yunet = None
        self.yunet_low = None
        self.sface = None
        self.yolo_model: Optional[YOLO] = None
        self.face_yolo_model: Optional[YOLO] = None
        self.plate_yolo_model: Optional[YOLO] = None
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

            self.yunet = cv2.FaceDetectorYN.create(str(yunet_file), "", (320, 320), score_threshold=0.55)
            self.yunet_low = cv2.FaceDetectorYN.create(str(yunet_file), "", (320, 320), score_threshold=0.28)
            self.sface = cv2.FaceRecognizerSF.create(str(sface_file), "")

            # Muat model YOLO yang tersedia tanpa saling menimpa antara wajah & plat
            loaded_models: dict[Path, YOLO] = {}
            for candidate in (FACE_YOLO_PATH, PLATE_YOLO_PATH):
                if candidate.exists() and candidate not in loaded_models:
                    loaded_models[candidate] = YOLO(str(candidate), task="detect")

            for path_key, m in loaded_models.items():
                names = [str(v).lower() for v in m.names.values()]
                has_plate = any("plate" in n or "plat" in n for n in names)
                has_face = any("face" in n or "wajah" in n for n in names)
                if has_plate and self.plate_yolo_model is None:
                    self.plate_yolo_model = m
                    self.yolo_has_plate_class = True
                if has_face and self.face_yolo_model is None:
                    self.face_yolo_model = m
                    self.yolo_has_face_class = True

            self.yolo_model = self.plate_yolo_model or self.face_yolo_model
            loaded_names = ", ".join(p.name for p in loaded_models) or "None"

            self.ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            if OCR_RESNET_PATH.exists():
                self.plate_resnet_ocr = PlateResNetOCR(OCR_RESNET_PATH)
            self.loaded = True
            print(
                f"[VisionEngine] Loaded | YuNet=OK | SFace=OK | YOLO={loaded_names} "
                f"(plate_cls={self.yolo_has_plate_class}, face_cls={self.yolo_has_face_class}) "
                f"| ResNetOCR={self.plate_resnet_ocr is not None} | EasyOCR=OK"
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

    @staticmethod
    def _is_lower_face_covered(img_bgr: np.ndarray, yunet_row: np.ndarray) -> bool:
        """
        Mendeteksi apakah area hidung-mulut wajah tertutup masker/kain pada citra berwarna (RGB):
        dahi/pipi atas terlihat kulit, sedangkan area hidung-mulut tidak menunjukkan kulit dan warnanya kontras.
        """
        h, w = img_bgr.shape[:2]
        fx, fy, fw, fh = (float(v) for v in yunet_row[:4])
        if fw < 36 or fh < 36:
            return False
        x1, y1 = max(0, int(round(fx))), max(0, int(round(fy)))
        x2, y2 = min(w, int(round(fx + fw))), min(h, int(round(fy + fh)))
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

    def _detect_faces_internal(
        self, img_bgr: np.ndarray
    ) -> tuple[np.ndarray, list[dict[str, Any]], list[tuple[float, float, float, float]], Optional[np.ndarray], bool]:
        """
        Mendeteksi wajah dengan YuNet (prioritas karena punya 5 landmark untuk segmentasi + SFace).
        Juga mengembalikan flag `obscured_face` jika wajah terdeteksi tertutup masker/visor/kurang jelas.
        """
        work_img, _ = adaptive_face_lighting(img_bgr)
        h, w = work_img.shape[:2]

        with self._infer_lock:
            self.yunet.setInputSize((w, h))
            _, raw_faces = self.yunet.detect(work_img)

        face_boxes_out: list[dict[str, Any]] = []
        face_boxes_px: list[tuple[float, float, float, float]] = []
        best_yunet_row: Optional[np.ndarray] = None
        best_area = -1.0
        obscured_face = False

        if raw_faces is not None and len(raw_faces) > 0:
            for row in raw_faces:
                fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                score = float(row[14])
                lm = row[4:14]
                tight = tighten_face_bbox((fx, fy, fx + fw, fy + fh), lm, w, h, min_size_px=16) or (
                    max(0.0, fx),
                    max(0.0, fy),
                    min(float(w), fx + fw),
                    min(float(h), fy + fh),
                )
                tx1, ty1, tx2, ty2 = tight
                area = (tx2 - tx1) * (ty2 - ty1)
                if area > best_area:
                    best_area = area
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

            if best_yunet_row is not None and self._is_lower_face_covered(work_img, best_yunet_row):
                obscured_face = True
                face_boxes_out.clear()
                face_boxes_px.clear()
                best_yunet_row = None

        # Deteksi wajah tertutup/buram (YuNet skor rendah atau YOLO wajah) untuk memicu suara peringatan
        if not face_boxes_out:
            with self._infer_lock:
                if self.yunet_low is not None:
                    self.yunet_low.setInputSize((w, h))
                    _, weak_faces = self.yunet_low.detect(work_img)
                    if weak_faces is not None and len(weak_faces) > 0:
                        obscured_face = True

                face_yolo = self.face_yolo_model or (self.yolo_model if self.yolo_has_face_class else None)
                if face_yolo is not None and self.yolo_has_face_class:
                    preds = face_yolo.predict(work_img, conf=0.35, imgsz=640, verbose=False)[0]
                    for box in preds.boxes:
                        cls_id = int(box.cls[0])
                        cls_name = str(face_yolo.names.get(cls_id, "")).lower()
                        if "face" not in cls_name and "wajah" not in cls_name:
                            continue
                        conf = float(box.conf[0])
                        if conf >= 0.45 and not obscured_face:
                            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                            face_boxes_px.append((x1, y1, x2, y2))
                            face_boxes_out.append(
                                {
                                    "label": "face",
                                    "confidence": round(conf, 2),
                                    "x1": round(max(0.0, x1) / w, 4),
                                    "y1": round(max(0.0, y1) / h, 4),
                                    "x2": round(min(float(w), x2) / w, 4),
                                    "y2": round(min(float(h), y2) / h, 4),
                                }
                            )
                        else:
                            obscured_face = True

        return work_img, face_boxes_out, face_boxes_px, best_yunet_row, obscured_face

    def _detect_plate_internal(
        self,
        img_bgr: np.ndarray,
        face_boxes_px: list[tuple[float, float, float, float]],
        fast_mode: bool = False,
    ) -> tuple[Optional[str], Optional[dict[str, Any]]]:
        h, w = img_bgr.shape[:2]

        # Jika model YOLO memiliki kelas plate khusus, prioritaskan crop dari YOLO plate
        plate_yolo = self.plate_yolo_model or (self.yolo_model if self.yolo_has_plate_class else None)
        if plate_yolo is not None and self.yolo_has_plate_class:
            with self._infer_lock:
                preds = plate_yolo.predict(img_bgr, conf=0.40, imgsz=640, verbose=False)[0]
            for box in preds.boxes:
                cls_id = int(box.cls[0])
                cls_name = str(plate_yolo.names.get(cls_id, "")).lower()
                if "plate" not in cls_name and "plat" not in cls_name:
                    continue
                x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 + 10 and y2 > y1 + 6:
                    crop = img_bgr[y1:y2, x1:x2]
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
            pbox = self.plate_resnet_ocr.detect_plate_box(img_bgr, face_boxes_px=face_boxes_px)
            if pbox is not None:
                px1, py1, px2, py2 = pbox
                crop = img_bgr[py1:py2, px1:px2]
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
                img_bgr,
                detail=1,
                canvas_size=canvas,
                mag_ratio=1.0 if fast_mode else 1.2,
                paragraph=False,
            )
        return parse_indonesian_plate(ocr_res, face_boxes_px, w, h)

    def extract_face_embedding(self, work_img: np.ndarray, yunet_row: Optional[np.ndarray], fallback_box: Optional[tuple[float, float, float, float]] = None) -> Optional[list[float]]:
        """
        Menerapkan segmentasi fokus wajah agar background tidak memengaruhi fitur biometrik,
        lalu mengekstrak vektor embedding 128-D ter-normalisasi L2 via OpenCV SFace.
        """
        with self._infer_lock:
            if yunet_row is not None:
                seg_img = apply_face_segmentation(work_img, [yunet_row], bg_keep_alpha=0.15)
                aligned = self.sface.alignCrop(seg_img, yunet_row)
                feat = self.sface.feature(aligned).ravel().astype(np.float32)
            elif fallback_box is not None:
                x1, y1, x2, y2 = (int(round(v)) for v in fallback_box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(work_img.shape[1], x2), min(work_img.shape[0], y2)
                if x2 <= x1 + 10 or y2 <= y1 + 10:
                    return None
                crop = cv2.resize(work_img[y1:y2, x1:x2], (112, 112), interpolation=cv2.INTER_AREA)
                feat = self.sface.feature(crop).ravel().astype(np.float32)
            else:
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
            small = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            small = img_bgr

        with self._infer_lock:
            _, face_boxes, face_boxes_px, _, obscured_face = self._detect_faces_internal(small)
            plate_candidate, plate_box = self._detect_plate_internal(small, face_boxes_px, fast_mode=True)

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
            work_img, face_boxes, face_boxes_px, yunet_row, obscured_face = self._detect_faces_internal(target_img)
            plate_number, plate_box = self._detect_plate_internal(target_img, face_boxes_px, fast_mode=False)

            embedding = None
            if face_boxes_px:
                embedding = self.extract_face_embedding(work_img, yunet_row, face_boxes_px[0])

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
