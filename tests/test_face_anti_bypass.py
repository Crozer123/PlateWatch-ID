"""
test_face_anti_bypass.py — Audit & Pengujian Menyeluruh Anti False-Positive Deteksi Wajah
=========================================================================================
Menguji seluruh celah kemungkinan lolos (tangan, lengan, kulit polos, kotak besar IoMin,
deteksi lemah yunet_low, landmark acak/terbalik, duplikasi kotak, masker, fallback SFace,
penyelamatan wajah kecil via ROI tahap-2, serta inferensi model ONNX + YuNet asli).

Jalankan dari folder `Deep learning plat`:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.vision_engine import VisionEngine, _box_iou, _standard_iou  # noqa: E402


def _make_valid_yunet_row(
    x: float,
    y: float,
    w: float,
    h: float,
    score: float = 0.92,
) -> np.ndarray:
    """Membuat row YuNet 15-elemen dengan anatomi wajah proporsional (re, le, nose, rm, lm)."""
    re_x, re_y = x + 0.30 * w, y + 0.36 * h
    le_x, le_y = x + 0.70 * w, y + 0.36 * h
    nose_x, nose_y = x + 0.50 * w, y + 0.56 * h
    rm_x, rm_y = x + 0.34 * w, y + 0.76 * h
    lm_x, lm_y = x + 0.66 * w, y + 0.76 * h
    return np.array(
        [x, y, w, h, re_x, re_y, le_x, le_y, nose_x, nose_y, rm_x, rm_y, lm_x, lm_y, score],
        dtype=np.float32,
    )


class _StubYoloBox:
    def __init__(self, x1: float, y1: float, x2: float, y2: float, conf: float, cls_id: int = 0):
        self.xyxy = [np.array([x1, y1, x2, y2], dtype=np.float32)]
        self.conf = [conf]
        self.cls = [cls_id]


class _StubYolo:
    def __init__(self, boxes: list[_StubYoloBox]):
        self.names = {0: "face"}
        self._boxes = boxes

    def predict(self, img, conf=0.40, imgsz=640, verbose=False):
        filtered = [b for b in self._boxes if float(b.conf[0]) >= conf]
        return [SimpleNamespace(boxes=filtered)]


class _StubYuNet:
    def __init__(self, rows: list[np.ndarray] | None = None):
        self._rows = rows or []
        self.last_size = None
        self.calls = 0

    def setInputSize(self, size):
        self.last_size = size

    def detect(self, img):
        self.calls += 1
        if not self._rows:
            return 1, None
        return 1, np.stack(self._rows, axis=0)


class _StubSFace:
    def alignCrop(self, img, row):
        return np.full((112, 112, 3), 120, dtype=np.uint8)

    def feature(self, crop):
        vec = np.zeros((1, 128), dtype=np.float32)
        vec[0, 0] = 1.0
        return vec


def _skin_bgr() -> tuple[int, int, int]:
    """Warna BGR yang terdeteksi jelas sebagai kulit di ruang YCrCb."""
    return (135, 168, 212)


def _make_hand_image(cluttered: bool = False) -> np.ndarray:
    """Membuat gambar tangan + 5 jari berwarna kulit manusia (skenario tangan di depan kamera)."""
    if cluttered:
        rng = np.random.default_rng(42)
        img = rng.integers(30, 210, size=(480, 640, 3), dtype=np.uint8)
    else:
        img = np.full((480, 640, 3), (45, 50, 55), dtype=np.uint8)
    skin = _skin_bgr()
    # Telapak tangan + 5 jari
    cv2.ellipse(img, (320, 290), (75, 90), 0, 0, 360, skin, -1)
    fingers = [
        ((235, 255), (210, 175), 24),
        ((275, 210), (265, 115), 22),
        ((318, 200), (318, 95), 24),
        ((360, 210), (370, 115), 22),
        ((395, 235), (420, 160), 20),
    ]
    for p1, p2, thick in fingers:
        cv2.line(img, p1, p2, skin, thick)
    # Pergelangan tangan
    cv2.rectangle(img, (275, 355), (365, 480), skin, -1)
    return img


def _make_masked_face_image(box: tuple[int, int, int, int]) -> np.ndarray:
    """Citra wajah dengan dahi/pipi atas kulit dan bagian bawah tertutup masker hitam/biru."""
    img = np.full((480, 640, 3), (140, 140, 140), dtype=np.uint8)
    x1, y1, x2, y2 = box
    mid_y = y1 + int((y2 - y1) * 0.50)
    img[y1:mid_y, x1:x2] = _skin_bgr()
    img[mid_y:y2, x1:x2] = (180, 70, 25)  # Masker biru gelap kontras non-kulit
    return img


class FaceAntiBypassLogicTests(unittest.TestCase):
    """Pengujian deterministik terhadap seluruh celah logika bypass deteksi wajah."""

    def _build_stub_engine(
        self,
        *,
        yolo_boxes: list[_StubYoloBox],
        yunet_rows: list[np.ndarray] | None = None,
        yunet_roi_rows: list[np.ndarray] | None = None,
        yunet_low_rows: list[np.ndarray] | None = None,
    ) -> VisionEngine:
        eng = VisionEngine()
        eng.loaded = True
        eng.face_yolo_model = _StubYolo(yolo_boxes)
        eng.yolo_model = eng.face_yolo_model
        eng.yolo_has_face_class = True
        eng.yunet = _StubYuNet(yunet_rows)
        eng.yunet_roi = _StubYuNet(yunet_roi_rows)
        eng.yunet_low = _StubYuNet(yunet_low_rows)
        eng.sface = _StubSFace()
        return eng

    def test_01_hand_high_conf_yolo_rejected_without_yunet_landmarks(self):
        """Celah utama: YOLO26n conf=0.95 pada tangan WAJIB ditolak jika YuNet tidak temukan wajah."""
        img = _make_hand_image()
        eng = self._build_stub_engine(
            yolo_boxes=[_StubYoloBox(220, 120, 410, 370, conf=0.95)],
            yunet_rows=[],
            yunet_roi_rows=[],
            yunet_low_rows=[],
        )
        _, boxes_out, boxes_px, best_row, obscured = eng._detect_faces_internal(img)
        self.assertEqual(boxes_out, [])
        self.assertEqual(boxes_px, [])
        self.assertIsNone(best_row)
        self.assertFalse(obscured, "Tangan polos tidak boleh memicu peringatan suara wajah tertutup")

    def test_02_low_conf_hand_does_not_trigger_obscured_voice_spam(self):
        """YOLO conf 0.42 pada tangan tidak boleh menandai obscured_face=True."""
        img = _make_hand_image()
        eng = self._build_stub_engine(
            yolo_boxes=[_StubYoloBox(240, 140, 390, 340, conf=0.42)],
            yunet_rows=[],
            yunet_roi_rows=[],
            yunet_low_rows=[],
        )
        _, boxes_out, _, _, obscured = eng._detect_faces_internal(img)
        self.assertEqual(boxes_out, [])
        self.assertFalse(obscured)

    def test_03_weak_yunet_low_cannot_validate_yolo_box(self):
        """Deteksi lemah yunet_low (0.38) tidak boleh meloloskan kotak sebagai wajah valid."""
        img = _make_hand_image()
        weak_row = _make_valid_yunet_row(240, 150, 130, 160, score=0.38)
        eng = self._build_stub_engine(
            yolo_boxes=[_StubYoloBox(235, 145, 375, 315, conf=0.72)],
            yunet_rows=[],
            yunet_roi_rows=[],
            yunet_low_rows=[weak_row],
        )
        _, boxes_out, _, best_row, obscured = eng._detect_faces_internal(img)
        self.assertEqual(boxes_out, [])
        self.assertIsNone(best_row)
        self.assertTrue(obscured)

    def test_04_giant_box_iomin_hijack_blocked_by_standard_iou(self):
        """Kotak palsu raksasa (tangan+badan+tepi wajah) tidak boleh membajak wajah asli via IoMin."""
        img = np.full((480, 640, 3), 150, dtype=np.uint8)
        real_row = _make_valid_yunet_row(200, 100, 80, 100, score=0.93)
        giant_box = (60, 40, 440, 440)
        real_box = (196, 96, 284, 204)
        self.assertGreaterEqual(_box_iou(giant_box, (200, 100, 280, 200)), 0.99)
        self.assertLess(_standard_iou(giant_box, (200, 100, 280, 200)), 0.10)

        eng = self._build_stub_engine(
            yolo_boxes=[
                _StubYoloBox(*giant_box, conf=0.96),
                _StubYoloBox(*real_box, conf=0.88),
            ],
            yunet_rows=[real_row],
            yunet_roi_rows=[],
        )
        _, boxes_out, boxes_px, best_row, _ = eng._detect_faces_internal(img)
        self.assertEqual(len(boxes_out), 1)
        x1, y1, x2, y2 = boxes_px[0]
        self.assertLess(x2 - x1, 120)
        self.assertIsNotNone(best_row)

    def test_05_hand_next_to_real_face_keeps_only_real_face(self):
        """Jika wajah asli dan tangan sama-sama di frame, hanya wajah asli yang lolos."""
        img = np.full((480, 640, 3), 150, dtype=np.uint8)
        real_row = _make_valid_yunet_row(90, 70, 110, 135, score=0.95)
        eng = self._build_stub_engine(
            yolo_boxes=[
                _StubYoloBox(88, 68, 202, 208, conf=0.92),   # Wajah asli
                _StubYoloBox(350, 200, 480, 360, conf=0.86), # Tangan di kanan
            ],
            yunet_rows=[real_row],
            yunet_roi_rows=[],
        )
        _, boxes_out, boxes_px, _, _ = eng._detect_faces_internal(img)
        self.assertEqual(len(boxes_out), 1)
        cx = 0.5 * (boxes_px[0][0] + boxes_px[0][2])
        self.assertLess(cx, 250, "Kotak yang lolos harus berada di wajah kiri, bukan tangan kanan")

    def test_06_duplicate_yolo_boxes_on_same_face_deduplicated_1to1(self):
        """Dua kotak YOLO tumpang tindih pada 1 wajah tidak boleh menghasilkan 2 kotak wajah."""
        img = np.full((480, 640, 3), 150, dtype=np.uint8)
        real_row = _make_valid_yunet_row(180, 100, 120, 150, score=0.94)
        eng = self._build_stub_engine(
            yolo_boxes=[
                _StubYoloBox(178, 98, 302, 252, conf=0.91),
                _StubYoloBox(186, 106, 308, 258, conf=0.79),
            ],
            yunet_rows=[real_row],
            yunet_roi_rows=[],
        )
        _, boxes_out, _, _, _ = eng._detect_faces_internal(img)
        self.assertEqual(len(boxes_out), 1)

    def test_07_anatomical_landmark_validator_rejects_impossible_geometries(self):
        """Geometri landmark mustahil (terbalik, mata tertukar, kolaps, rasio lengan, NaN) wajib ditolak."""
        valid = _make_valid_yunet_row(100, 100, 100, 125, score=0.90)
        self.assertTrue(VisionEngine._is_valid_face_landmarks(valid, 640, 480))

        # 1. Wajah terbalik (mulut di atas mata)
        upside_down = valid.copy()
        upside_down[5], upside_down[7] = 195, 195
        upside_down[11], upside_down[13] = 130, 130
        self.assertFalse(VisionEngine._is_valid_face_landmarks(upside_down, 640, 480))

        # 2. Mata kiri & kanan tertukar
        swapped_eyes = valid.copy()
        swapped_eyes[4], swapped_eyes[6] = swapped_eyes[6], swapped_eyes[4]
        self.assertFalse(VisionEngine._is_valid_face_landmarks(swapped_eyes, 640, 480))

        # 3. Mata kolaps (jarak antar mata terlalu kecil)
        collapsed = valid.copy()
        collapsed[4], collapsed[6] = 150, 152
        self.assertFalse(VisionEngine._is_valid_face_landmarks(collapsed, 640, 480))

        # 4. Hidung di atas mata
        nose_above = valid.copy()
        nose_above[9] = 120
        self.assertFalse(VisionEngine._is_valid_face_landmarks(nose_above, 640, 480))

        # 5. Landmark keluar jauh dari bbox
        out_of_box = valid.copy()
        out_of_box[8] = 350
        self.assertFalse(VisionEngine._is_valid_face_landmarks(out_of_box, 640, 480))

        # 6. Rasio aspek ekstrem (lengan memanjang 240x45)
        arm_shape = _make_valid_yunet_row(100, 100, 240, 45, score=0.90)
        self.assertFalse(VisionEngine._is_valid_face_landmarks(arm_shape, 640, 480))

        # 7. Koordinat NaN
        nan_row = valid.copy()
        nan_row[4] = np.nan
        self.assertFalse(VisionEngine._is_valid_face_landmarks(nan_row, 640, 480))

    def test_08_stage2_roi_rescues_small_genuine_face(self):
        """Wajah asli kecil yang terlewat YuNet full-frame tetap terselamatkan lewat ROI tahap-2."""
        img = np.full((480, 640, 3), 150, dtype=np.uint8)
        # Kotak YOLO kecil (40x50) di (280, 180, 320, 230) -> pad 30% = roi rx1=268, ry1=165, roi_w=64, roi_h=80
        # min_side=64 -> scale = 160/64 = 2.5 -> up_w=160, up_h=200
        # Di dalam koordinat roi_up, wajah tepat berada di x=(12*2.5)=30, y=(15*2.5)=37.5, w=100, h=125
        roi_row = _make_valid_yunet_row(30, 37.5, 100, 125, score=0.84)
        eng = self._build_stub_engine(
            yolo_boxes=[_StubYoloBox(280, 180, 320, 230, conf=0.78)],
            yunet_rows=[],
            yunet_roi_rows=[roi_row],
        )
        _, boxes_out, boxes_px, best_row, obscured = eng._detect_faces_internal(img)
        self.assertEqual(len(boxes_out), 1)
        self.assertIsNotNone(best_row)
        self.assertFalse(obscured)
        # Landmark hasil mapping harus kembali akurat ke area (280..320, 180..230)
        self.assertTrue(275 <= float(best_row[0]) <= 286)
        self.assertTrue(175 <= float(best_row[1]) <= 186)

    def test_09_masked_face_triggers_obscured_and_rejects_face(self):
        """Wajah bermasker wajib ditolak (face_detected=False) dan memicu obscured_face=True."""
        box = (220, 110, 350, 270)
        img = _make_masked_face_image(box)
        masked_row = _make_valid_yunet_row(220, 110, 130, 160, score=0.88)

        # Kasus A: YuNet deteksi mata+dahi
        eng_a = self._build_stub_engine(
            yolo_boxes=[_StubYoloBox(*box, conf=0.85)],
            yunet_rows=[masked_row],
        )
        _, boxes_a, _, row_a, obs_a = eng_a._detect_faces_internal(img)
        self.assertEqual(boxes_a, [])
        self.assertIsNone(row_a)
        self.assertTrue(obs_a)

        # Kasus B: YuNet gagal deteksi karena masker penuh, hanya YOLO conf >= 0.65
        eng_b = self._build_stub_engine(
            yolo_boxes=[_StubYoloBox(*box, conf=0.80)],
            yunet_rows=[],
            yunet_roi_rows=[],
        )
        _, boxes_b, _, row_b, obs_b = eng_b._detect_faces_internal(img)
        self.assertEqual(boxes_b, [])
        self.assertIsNone(row_b)
        self.assertTrue(obs_b)

    def test_10_primary_face_sorting_aligns_best_yunet_row_with_index_zero(self):
        """Pada 2 wajah (pembonceng kecil vs pengendara besar), index 0 dan best_yunet_row wajib konsisten."""
        img = np.full((480, 640, 3), 150, dtype=np.uint8)
        small_row = _make_valid_yunet_row(60, 60, 60, 75, score=0.95)
        large_row = _make_valid_yunet_row(300, 100, 140, 175, score=0.86)
        eng = self._build_stub_engine(
            yolo_boxes=[
                _StubYoloBox(58, 58, 122, 137, conf=0.96),   # Kecil tapi conf lebih tinggi
                _StubYoloBox(298, 98, 442, 277, conf=0.85),  # Besar (pengendara utama)
            ],
            yunet_rows=[small_row, large_row],
        )
        _, boxes_out, boxes_px, best_row, _ = eng._detect_faces_internal(img)
        self.assertEqual(len(boxes_out), 2)
        self.assertIsNotNone(best_row)
        # Index 0 harus wajah terbesar (sekitar x=300..440) dan cocok dengan best_yunet_row
        self.assertGreater(boxes_px[0][0], 280)
        self.assertAlmostEqual(float(best_row[0]), 300.0, delta=1.0)

    def test_11_extract_face_embedding_blocks_unaligned_fallback_by_default(self):
        """SFace tidak boleh mengekstrak embedding dari kotak mentah tanpa landmark YuNet."""
        img = _make_hand_image()
        eng = self._build_stub_engine(yolo_boxes=[])
        emb_none = eng.extract_face_embedding(img, yunet_row=None, fallback_box=(220, 120, 400, 350))
        self.assertIsNone(emb_none)
        valid_row = _make_valid_yunet_row(220, 120, 120, 150, score=0.92)
        emb_ok = eng.extract_face_embedding(img, yunet_row=valid_row)
        self.assertIsNotNone(emb_ok)
        self.assertEqual(len(emb_ok), 128)

    def test_12_yunet_headlight_pareidolia_rejected_when_yolo_disagrees(self):
        """Pareidolia YuNet (mis. lampu/gril depan Honda Beat score=0.83) WAJIB ditolak jika YOLO26n menolak."""
        img = np.full((480, 640, 3), (40, 40, 180), dtype=np.uint8)
        fake_headlight_row = _make_valid_yunet_row(180, 120, 140, 160, score=0.83)
        eng = self._build_stub_engine(
            yolo_boxes=[],
            yunet_rows=[fake_headlight_row],
            yunet_roi_rows=[],
        )
        _, boxes_out, _, best_row, obscured = eng._detect_faces_internal(img)
        self.assertEqual(boxes_out, [])
        self.assertIsNone(best_row)
        self.assertFalse(obscured)


class RealOnnxModelsAdversarialTests(unittest.TestCase):
    """Uji langsung dengan model asli (face_best.onnx + YuNet + SFace + EasyOCR)."""

    @classmethod
    def setUpClass(cls):
        cls.engine = VisionEngine()
        cls.engine.load()

    def test_real_models_zero_false_positives_on_hands_skin_and_clutter(self):
        rng = np.random.default_rng(2026)
        skin = _skin_bgr()

        # 1. Gambar gelap kosong
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        # 2. Penuh warna kulit (telapak tangan menutup kamera)
        full_skin = np.full((480, 640, 3), skin, dtype=np.uint8)
        # 3. Tangan + 5 jari di latar gelap
        hand_dark = _make_hand_image(cluttered=False)
        # 4. Tangan + 5 jari di latar ramai
        hand_cluttered = _make_hand_image(cluttered=True)
        # 5. Lengan diagonal berwarna kulit
        arm_img = np.full((480, 640, 3), (60, 60, 70), dtype=np.uint8)
        cv2.line(arm_img, (40, 420), (580, 120), skin, 95)
        # 6. Oval kulit miring tanpa fitur wajah
        oval_skin = np.full((480, 640, 3), (90, 90, 90), dtype=np.uint8)
        cv2.ellipse(oval_skin, (320, 240), (85, 110), 15, 0, 360, skin, -1)
        # 7. Oval kulit dengan 2 titik gelap (menyerupai mata palsu di punggung tangan/kancing)
        fake_dots = oval_skin.copy()
        cv2.circle(fake_dots, (290, 210), 8, (30, 30, 30), -1)
        cv2.circle(fake_dots, (350, 210), 8, (30, 30, 30), -1)
        # 8. Noise tekstur tinggi
        noise = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        # 9. Pola baju garis-garis
        stripes = np.zeros((480, 640, 3), dtype=np.uint8)
        for x in range(0, 640, 24):
            stripes[:, x : x + 12] = (200, 180, 170)
        # 10. Hanya plat nomor motor tanpa pengendara
        plate_only = np.full((480, 640, 3), (50, 50, 50), dtype=np.uint8)
        cv2.rectangle(plate_only, (180, 200), (460, 290), (20, 20, 20), -1)
        cv2.putText(plate_only, "P 1234 AB", (200, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (245, 245, 245), 3)

        adversarial_cases = {
            "blank": blank,
            "full_skin_palm": full_skin,
            "hand_dark_bg": hand_dark,
            "hand_cluttered_bg": hand_cluttered,
            "skin_forearm": arm_img,
            "plain_skin_oval": oval_skin,
            "skin_oval_two_dots": fake_dots,
            "random_noise": noise,
            "striped_shirt": stripes,
            "plate_only": plate_only,
        }

        for name, frame in adversarial_cases.items():
            with self.subTest(case=name):
                det = self.engine.detect_frame_presence(frame)
                self.assertFalse(det["face_detected"], f"False positive face pada kasus {name}: {det['boxes']}")
                self.assertFalse(
                    any(b["label"] == "face" for b in det["boxes"]),
                    f"Box face muncul pada kasus {name}: {det['boxes']}",
                )
                full = self.engine.analyze_full(frame)
                self.assertFalse(full["face_detected"], f"analyze_full false positive pada {name}")
                self.assertIsNone(full["face_embedding"], f"Embedding palsu terbentuk pada {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
