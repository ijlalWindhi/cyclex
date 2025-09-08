import cv2
import numpy as np

def _lbp_gray(img: np.ndarray) -> np.ndarray:
    # uniform LBP 8-neighbors radius 1 (59 bins)
    h, w = img.shape
    lbp = np.zeros((h-2, w-2), dtype=np.uint8)
    center = img[1:-1, 1:-1]
    codes = [
        (img[0:-2,0:-2], 1), (img[0:-2,1:-1], 2), (img[0:-2,2:  ], 4),
        (img[1:-1,2:  ], 8), (img[2:  ,2:  ], 16), (img[2:  ,1:-1], 32),
        (img[2:  ,0:-2], 64), (img[1:-1,0:-2], 128),
    ]
    for neigh, bit in codes:
        lbp |= (neigh >= center).astype(np.uint8) * bit
    # map to uniform patterns
    def transitions(x):
        b = np.unpackbits(np.array([x], dtype=np.uint8))[::-1]
        return np.sum(b[:-1] != b[1:]) + (b[-1] != b[0])
    lut = np.array([i if transitions(i) <= 2 else 58 for i in range(256)], dtype=np.uint8)
    u = lut[lbp]
    hist, _ = np.histogram(u, bins=59, range=(0,59), density=True)
    return hist.astype(np.float32)

def compute_features(img_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(img_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image bytes")
    h, w = bgr.shape[:2]
    # resize conservative (maks 640px)
    scale = 640.0 / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 1) HSV histogram (3x16 = 48)
    hist_h = cv2.calcHist([hsv],[0],None,[16],[0,180]).flatten()
    hist_s = cv2.calcHist([hsv],[1],None,[16],[0,256]).flatten()
    hist_v = cv2.calcHist([hsv],[2],None,[16],[0,256]).flatten()
    hsv_hist = np.concatenate([hist_h, hist_s, hist_v]); hsv_hist /= (np.sum(hsv_hist)+1e-6)

    # 2) Edge orientation (8 bins)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = (ang/45).astype(np.int32) % 8
    e_hist = np.bincount(bins.flatten(), weights=mag.flatten(), minlength=8).astype(np.float32)
    e_hist /= (np.sum(e_hist)+1e-6)

    # 3) Edge density grid (4x4 = 16)
    edges = cv2.Canny(gray, 60, 150)
    hh, ww = edges.shape
    gfeat = []
    for i in range(4):
        for j in range(4):
            y1,y2 = int(i*hh/4), int((i+1)*hh/4)
            x1,x2 = int(j*ww/4), int((j+1)*ww/4)
            patch = edges[y1:y2, x1:x2]
            gfeat.append(np.mean(patch>0))
    gfeat = np.array(gfeat, dtype=np.float32)

    # 4) LBP (59)
    lbp = _lbp_gray(gray)

    feat = np.concatenate([hsv_hist, e_hist, gfeat, lbp]).astype(np.float32)   # 48+8+16+59 = 131
    # L2 normalize
    feat /= (np.linalg.norm(feat)+1e-6)
    return feat
