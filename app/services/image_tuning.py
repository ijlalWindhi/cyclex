from __future__ import annotations

from typing import Tuple, Dict, Any
import cv2
import numpy as np
import hashlib
from pathlib import Path
from datetime import datetime

from app.utils.logger import get_logger

logger = get_logger(__name__)

# -------------------------
# Tunables (kept conservative to preserve behavior)
# -------------------------
_GRAYWORLD_EPS = 1e-6
_PANEL_ROI_FRAC = 0.55        # examine bottom-right quadrant from 55% width/height
_PANEL_MIN_AREA_FRAC = 0.05   # ignore tiny contours (<5% of ROI)
_PANEL_PAD = 6                # crop padding in pixels
_CLAHE_CLIP = 2.0
_CLAHE_TILE = (8, 8)
_DENOISE_H = 5
_DENOISE_H_COLOR = 5
_DENOISE_TPL = 7
_DENOISE_SRCH = 21
_RESIZE_MIN_SIDE = 512
_JPEG_QUALITY = 90

# Fixed-strip ratios for "knowledge" images (panel uniform)
_KNOWLEDGE_STRIP_RATIO = 0.28     # cut ~28% of height from bottom
_KNOWLEDGE_STRIP_MARGIN = 0.01    # small safety margin

# ============ DEBUG HELPERS (tuning) ============
def _mk_tune_debug_dir(image_bytes: bytes) -> str | None:
    """
    Aktifkan dengan SGN_TUNE_DEBUG=1 (opsional SGN_TUNE_DEBUG_DIR untuk base folder).
    Folder per-run: <base>/YYYYmmdd-HHMMSS_<hash8>/
    """
    h  = hashlib.sha1(image_bytes).hexdigest()[:8]
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = Path("./tune_debug")
    try:
        dst = base / f"{ts}_{h}"
        dst.mkdir(parents=True, exist_ok=True)
        return str(dst)
    except Exception:
        try:
            dst = Path("/tmp/tune_debug") / f"{ts}_{h}"
            dst.mkdir(parents=True, exist_ok=True)
            return str(dst)
        except Exception:
            return None

def _tune_dbg_save_np(dirpath: str | None, name: str, img: np.ndarray) -> None:
    if not dirpath:
        return
    try:
        cv2.imwrite(str(Path(dirpath) / name), img)
    except Exception:
        pass
# ================================================


def _grayworld_white_balance(bgr: np.ndarray) -> np.ndarray:
    """
    Gray-world white balance: scale B, G, R channels so their means approach equality.
    Keeps texture (no smoothing). Input/Output: uint8 BGR.
    """
    b, g, r = cv2.split(bgr.astype(np.float32))
    mean_b, mean_g, mean_r = b.mean(), g.mean(), r.mean()
    mean_gray = (mean_b + mean_g + mean_r) / 3.0 + _GRAYWORLD_EPS
    # Avoid div-by-zero by adding epsilon in denominator through mean_gray only
    b *= (mean_gray / (mean_b + _GRAYWORLD_EPS))
    g *= (mean_gray / (mean_g + _GRAYWORLD_EPS))
    r *= (mean_gray / (mean_r + _GRAYWORLD_EPS))
    wb = cv2.merge([b, g, r])
    return np.clip(wb, 0, 255).astype(np.uint8)


def _remove_bottomright_black_panel(bgr: np.ndarray) -> np.ndarray:
    """
    Detect the black overlay panel at the bottom-right corner and remove it by cropping.
    Strategy:
      - Search in the bottom-right ROI.
      - Find the largest dark contour (via Otsu threshold).
      - Compute two crop candidates:
          1) Keep top region above panel (remove full bottom area below panel top).
          2) Keep left region left of panel (remove full right area right of panel left).
      - Return the crop with larger remaining area (ensures panel fully removed).

    If no plausible panel is found, returns the original image unchanged.
    """
    h, w = bgr.shape[:2]
    roi_y1 = int(h * _PANEL_ROI_FRAC)
    roi_x1 = int(w * _PANEL_ROI_FRAC)
    if roi_y1 >= h or roi_x1 >= w:
        return bgr  # degenerate small image

    roi = bgr[roi_y1:h, roi_x1:w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return bgr

    c = max(cnts, key=cv2.contourArea)
    x, y, cw, ch = cv2.boundingRect(c)
    area = cw * ch
    roi_area = roi.shape[0] * roi.shape[1]
    if roi_area <= 0:
        return bgr
    if area < (_PANEL_MIN_AREA_FRAC * roi_area):
        # Too small to be the panel
        return bgr

    pad = _PANEL_PAD
    # Global coordinates of panel's left/top edges (with padding)
    cut_x = max(roi_x1 + x - pad, 0)
    cut_y = max(roi_y1 + y - pad, 0)

    # Candidate 1: crop bottom -> keep [0:cut_y, 0:w]
    crop_top = bgr[0:cut_y, 0:w] if cut_y > 0 else None
    area_top = (crop_top.shape[0] * crop_top.shape[1]) if crop_top is not None else -1

    # Candidate 2: crop right -> keep [0:h, 0:cut_x]
    crop_left = bgr[0:h, 0:cut_x] if cut_x > 0 else None
    area_left = (crop_left.shape[0] * crop_left.shape[1]) if crop_left is not None else -1

    # Choose larger area (both guarantee full panel removal)
    if area_top >= area_left and crop_top is not None and area_top > 0:
        return crop_top
    if crop_left is not None and area_left > 0:
        return crop_left

    return bgr


def _fixed_bottom_strip(bgr: np.ndarray, *, strip_ratio: float, margin: float = 0.0) -> np.ndarray:
    """
    Deterministic crop for knowledge images: remove a constant bottom strip (vertical crop).
    - strip_ratio: fraction of image height to cut from bottom (0..1)
    - margin: small additive fraction to ensure panel fully removed
    """
    h, w = bgr.shape[:2]
    # clamp and add small margin
    ratio = max(0.0, min(0.9, float(strip_ratio) + float(margin)))
    cut_y = int(round(h * (0.99 - ratio)))
    cut_y = max(1, min(h, cut_y))
    return bgr[0:cut_y, 0:w]


def _clahe_contrast(bgr: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE on L channel in LAB color space to improve local contrast,
    then convert back to BGR.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=_CLAHE_CLIP, tileGridSize=_CLAHE_TILE)
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def _denoise(bgr: np.ndarray) -> np.ndarray:
    """
    Light denoising that preserves texture (important for embeddings).
    Uses fastNlMeansDenoisingColored with conservative parameters.
    """
    return cv2.fastNlMeansDenoisingColored(
        bgr,
        None,
        h=_DENOISE_H,
        hColor=_DENOISE_H_COLOR,
        templateWindowSize=_DENOISE_TPL,
        searchWindowSize=_DENOISE_SRCH,
    )


def _resize_keep_ratio(bgr: np.ndarray, target_min_side: int = _RESIZE_MIN_SIDE) -> np.ndarray:
    """
    Upscale-only resize to ensure the shorter side >= target_min_side (keeps aspect ratio).
    If the image is already larger, returns as-is.
    """
    h, w = bgr.shape[:2]
    m = min(h, w)
    if m <= 0:
        return bgr
    scale = target_min_side / float(m)
    if scale <= 1.0:
        return bgr
    nh, nw = int(round(h * scale)), int(round(w * scale))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)

# -------------------------
# Public APIs
# -------------------------

def tune_for_vision(image_bytes: bytes, *, panel_mode: str = "auto") -> Tuple[bytes, Dict[str, Any]]:
    """
    Purpose: Prepare images for vision models to reduce noise/panel bias and
    improve contrast/size consistency.

    Pipeline:
      1) Decode
      2) Gray-world white balance
      3) Remove black panel:
         - panel_mode='fixed' → deterministic bottom strip crop (knowledge images)
         - panel_mode='auto'  → heuristic bottom-right detection (default)
      4) Light denoise (fastNlMeans)
      5) CLAHE (contrast on L channel)
      6) Upscale-only to min-side = 512
      7) Encode JPEG (quality=90)

    Returns:
      (jpeg_bytes, meta_dict) where meta contains format, quality, steps (list), width, height, crop info.

    Raises:
      ValueError: when image cannot be decoded.
      RuntimeError: when JPEG encoding fails.
    """
    try:
        arr = np.frombuffer(image_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        _tune_dbg_dir = _mk_tune_debug_dir(image_bytes)
        _tune_dbg_save_np(_tune_dbg_dir, "00_input.jpg", bgr)
        if bgr is None:
            raise ValueError("Invalid image bytes for tuning")

        steps = []

        # 1) White balance (Gray-world)
        bgr = _grayworld_white_balance(bgr)
        _tune_dbg_save_np(_tune_dbg_dir, "10_white_balance.jpg", bgr)
        steps.append("Gray-world white balance (equalize RGB channel means)")

        # 2) Remove panel
        crop_info: Dict[str, Any] = {"mode": panel_mode}
        if panel_mode == "fixed":
            bgr = _fixed_bottom_strip(
                bgr,
                strip_ratio=_KNOWLEDGE_STRIP_RATIO,
                margin=_KNOWLEDGE_STRIP_MARGIN,
            )
            crop_info.update({"type": "bottom-strip", "ratio": _KNOWLEDGE_STRIP_RATIO, "margin": _KNOWLEDGE_STRIP_MARGIN})
            _tune_dbg_save_np(_tune_dbg_dir, "20_after_crop.jpg", bgr)
            steps.append("Crop fixed bottom strip (knowledge panel)")
        else:
            bgr = _remove_bottomright_black_panel(bgr)
            crop_info.update({"type": "auto"})
            _tune_dbg_save_np(_tune_dbg_dir, "20_after_crop.jpg", bgr)
            steps.append("Remove bottom-right black panel via cropping to avoid embedding bias")

        # 3) Light denoise
        bgr = _denoise(bgr)
        _tune_dbg_save_np(_tune_dbg_dir, "30_denoise.jpg", bgr)
        steps.append("Light denoise (fastNlMeans) preserving texture")

        # 4) CLAHE on L channel (LAB)
        bgr = _clahe_contrast(bgr)
        _tune_dbg_save_np(_tune_dbg_dir, "40_clahe.jpg", bgr)
        steps.append("Adaptive contrast (CLAHE on LAB-L channel)")

        # 5) Resize (upscale-only) to ensure min-side = 512
        bgr = _resize_keep_ratio(bgr, target_min_side=_RESIZE_MIN_SIDE)
        _tune_dbg_save_np(_tune_dbg_dir, "50_resize.jpg", bgr)
        steps.append(f"Upscale-only resize (min-side = {_RESIZE_MIN_SIDE}) for model consistency")

        # 6) Encode to JPEG (quality=90)
        ok, out = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY])
        if not ok:
            raise RuntimeError("Failed to encode tuned image as JPEG")
        tuned_bytes = out.tobytes()

        meta: Dict[str, Any] = {
            "format": "image/jpeg",
            "quality": _JPEG_QUALITY,
            "steps": steps,
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
            "crop": crop_info,
        }
        _tune_dbg_save_np(_tune_dbg_dir, "50_resize.jpg", bgr)
        return tuned_bytes, meta

    except Exception as exc:
        logger.exception("tune_for_vision failed: %s", exc)
        raise
