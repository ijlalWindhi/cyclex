from __future__ import annotations

import cv2
import numpy as np

from app.utils.logger import get_logger

logger = get_logger(__name__)

# Tunables (kept conservative to preserve behavior)
_MAX_SIDE = 640.0
_CANNY_LO = 60
_CANNY_HI = 150


def _lbp_gray(img: np.ndarray) -> np.ndarray:
    """
    Compute uniform LBP (8-neighbors, radius=1) histogram for a grayscale image.
    Returns a (59,) float32 histogram normalized by density=True.

    Notes:
      - Produces 59-bin uniform LBP (values 0..58, where 58 is "non-uniform" bucket).
      - Expects img to be 2D grayscale (H, W) with dtype uint8.
    """
    # uniform LBP 8-neighbors radius 1 (59 bins)
    h, w = img.shape
    if h < 3 or w < 3:
        # Too small for LBP 3x3 neighborhood; return empty-safe histogram
        hist = np.zeros(59, dtype=np.float32)
        hist[58] = 1.0
        return hist

    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    center = img[1:-1, 1:-1]

    codes = [
        (img[0:-2, 0:-2], 1),
        (img[0:-2, 1:-1], 2),
        (img[0:-2, 2:], 4),
        (img[1:-1, 2:], 8),
        (img[2:, 2:], 16),
        (img[2:, 1:-1], 32),
        (img[2:, 0:-2], 64),
        (img[1:-1, 0:-2], 128),
    ]
    for neigh, bit in codes:
        lbp |= (neigh >= center).astype(np.uint8) * bit

    # Map to uniform patterns via LUT
    def _transitions(x: int) -> int:
        b = np.unpackbits(np.array([x], dtype=np.uint8))[::-1]
        return int(np.sum(b[:-1] != b[1:]) + (b[-1] != b[0]))

    lut = np.fromiter(
        (i if _transitions(i) <= 2 else 58 for i in range(256)),
        dtype=np.uint8,
        count=256,
    )
    u = lut[lbp]
    hist, _ = np.histogram(u, bins=59, range=(0, 59), density=True)
    return hist.astype(np.float32)


# -------------------------
# Public APIs
# -------------------------

def compute_features(img_bytes: bytes) -> np.ndarray:
    """
    Purpose: Compute a compact, hand-crafted feature vector (131-dim) from an image.
    Components:
      1) HSV histograms: H(16) + S(16) + V(16) = 48 dims
      2) Edge orientation histogram (8 bins) weighted by gradient magnitude
      3) Edge density grid (4x4 cells) = 16 dims
      4) Uniform LBP histogram (59 bins)
    Returns:
      np.ndarray of shape (131,) float32, L2-normalized.
    Raises:
      ValueError if the image cannot be decoded.
    """
    try:
        arr = np.frombuffer(img_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid image bytes")

        h, w = bgr.shape[:2]

        # Conservative resize (max side <= 640px)
        max_side = float(max(h, w))
        scale = _MAX_SIDE / max_side if max_side > 0 else 1.0
        if scale < 1.0:
            bgr = cv2.resize(
                bgr,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # 1) HSV histograms (16 bins each) -> 48 dims
        hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
        hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
        hsv_hist = np.concatenate([hist_h, hist_s, hist_v]).astype(np.float32)
        hsv_hist /= (np.sum(hsv_hist) + 1e-6)

        # 2) Edge orientation histogram (8 bins), weighted by gradient magnitude
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        bins = (ang / 45).astype(np.int32) % 8
        e_hist = np.bincount(
            bins.ravel(),
            weights=mag.ravel(),
            minlength=8,
        ).astype(np.float32)
        e_hist /= (np.sum(e_hist) + 1e-6)

        # 3) Edge density grid (4x4 cells) -> 16 dims
        edges = cv2.Canny(gray, _CANNY_LO, _CANNY_HI)
        hh, ww = edges.shape
        gfeat = []
        for i in range(4):
            for j in range(4):
                y1, y2 = int(i * hh / 4), int((i + 1) * hh / 4)
                x1, x2 = int(j * ww / 4), int((j + 1) * ww / 4)
                patch = edges[y1:y2, x1:x2]
                gfeat.append(float(np.mean(patch > 0)))
        gfeat = np.asarray(gfeat, dtype=np.float32)

        # 4) LBP (59 bins)
        lbp = _lbp_gray(gray)

        # Concatenate -> 48 + 8 + 16 + 59 = 131
        feat = np.concatenate([hsv_hist, e_hist, gfeat, lbp]).astype(np.float32)

        # L2 normalize (stable with epsilon)
        norm = float(np.linalg.norm(feat))
        feat /= (norm + 1e-6)

        # (Optional) sanity check in debug logs
        if __debug__:
            if feat.shape[0] != 131:
                logger.warning("Unexpected feature length: %d", feat.shape[0])

        return feat

    except Exception as exc:
        # Keep raising ValueError for decode issues; for others, log and re-raise
        logger.exception("compute_features failed: %s", exc)
        # Preserve original behavior: invalid decode raises ValueError,
        # other errors should also surface to caller for proper handling.
        raise
