# app/services/image_tuning.py
from __future__ import annotations
from typing import Tuple, Dict, Any

import cv2
import numpy as np

def _grayworld_white_balance(bgr: np.ndarray) -> np.ndarray:
    # Gray-world WB: menyeimbangkan channel agar mean R,G,B mendekati sama
    b, g, r = cv2.split(bgr.astype(np.float32))
    mean_b, mean_g, mean_r = b.mean(), g.mean(), r.mean()
    mean_gray = (mean_b + mean_g + mean_r) / 3.0 + 1e-6
    b *= (mean_gray / mean_b)
    g *= (mean_gray / mean_g)
    r *= (mean_gray / mean_r)
    wb = cv2.merge([b, g, r])
    wb = np.clip(wb, 0, 255).astype(np.uint8)
    return wb

def _remove_bottomright_black_panel(bgr: np.ndarray) -> np.ndarray:
    """
    Deteksi 'kotak hitam' di pojok kanan bawah (panel overlay OCR).
    PERUBAHAN: Alih-alih inpaint/blur, kita melakukan CROP untuk menghilangkan panel.
    Strategi: deteksi bounding box panel di kuadran kanan-bawah, lalu pilih
    pemotongan terbesar yang TETAP menghapus panel sepenuhnya:
      - Potong seluruh bagian bawah di atas tepi atas panel, ATAU
      - Potong seluruh sisi kanan di kiri tepi kiri panel.
    Pilih hasil dengan area yang tersisa paling besar.
    """
    h, w = bgr.shape[:2]
    roi_y1 = int(h * 0.55)
    roi_x1 = int(w * 0.55)
    roi = bgr[roi_y1:h, roi_x1:w]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return bgr

    c = max(cnts, key=cv2.contourArea)
    x, y, cw, ch = cv2.boundingRect(c)
    area = cw * ch
    if area < (0.05 * roi.shape[0] * roi.shape[1]):  # terlalu kecil → abaikan
        return bgr

    pad = 6
    # Koordinat global tepi kiri & atas panel (dengan padding)
    cut_x = max(roi_x1 + x - pad, 0)
    cut_y = max(roi_y1 + y - pad, 0)

    # Kandidat 1: crop bawah → simpan 0:cut_y, 0:w
    top_h = max(cut_y, 0)
    crop_top = bgr[0:top_h, 0:w] if top_h > 0 else None
    area_top = (crop_top.shape[0] * crop_top.shape[1]) if crop_top is not None else -1

    # Kandidat 2: crop kanan → simpan 0:h, 0:cut_x
    left_w = max(cut_x, 0)
    crop_left = bgr[0:h, 0:left_w] if left_w > 0 else None
    area_left = (crop_left.shape[0] * crop_left.shape[1]) if crop_left is not None else -1

    # Pilih hasil dengan area terbesar (tetap menjamin panel terpotong habis)
    if area_top >= area_left and crop_top is not None and area_top > 0:
        return crop_top
    if crop_left is not None and area_left > 0:
        return crop_left

    return bgr

def _clahe_contrast(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def _denoise(bgr: np.ndarray) -> np.ndarray:
    # Denoise ringan agar tekstur tetap (penting untuk embedding)
    return cv2.fastNlMeansDenoisingColored(bgr, None, h=5, hColor=5, templateWindowSize=7, searchWindowSize=21)

def _resize_keep_ratio(bgr: np.ndarray, target_min_side: int = 512) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = target_min_side / float(min(h, w))
    if scale <= 1.0:
        return bgr
    nh, nw = int(round(h * scale)), int(round(w * scale))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)

def tune_for_vision(image_bytes: bytes) -> Tuple[bytes, Dict[str, Any]]:
    """
    Pipeline tuning:
    1) Decode → 2) Grayworld WB → 3) Hapus/mask panel hitam kanan-bawah → 4) Denoise ringan
    5) CLAHE (kontras) → 6) Resize min-side=512 → 7) Encode JPEG (quality=90)
    """
    arr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image bytes for tuning")

    steps = []

    # 1) White balance (Grayworld)
    bgr = _grayworld_white_balance(bgr)
    steps.append("Grayworld white-balance (menyetarakan kanal RGB)")

    # 2) Remove/mask bottom-right black panel
    bgr = _remove_bottomright_black_panel(bgr)
    steps.append("Hilangkan panel hitam pojok kanan bawah (crop, bukan blur/inpaint) agar tidak bias embedding")

    # 3) Denoise ringan
    bgr = _denoise(bgr)
    steps.append("Denoise ringan (fastNlMeans) menjaga tekstur penting")

    # 4) CLAHE di channel L (LAB)
    bgr = _clahe_contrast(bgr)
    steps.append("Kontras adaptif (CLAHE) untuk konsistensi pencahayaan")

    # 5) Resize minimum side = 512 (naikkan saja; tidak menurunkan jika sudah besar)
    bgr = _resize_keep_ratio(bgr, target_min_side=512)
    steps.append("Resize menjaga rasio (min-side = 512) untuk konsistensi input model vision")

    # 6) Encode ke JPEG kualitas tinggi
    ok, out = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to encode tuned image as JPEG")
    tuned_bytes = out.tobytes()

    meta: Dict[str, Any] = {
        "format": "image/jpeg",
        "quality": 90,
        "steps": steps,
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
    }
    return tuned_bytes, meta
