"""Family B2 - Grey-Level Co-occurrence Matrix statistics (from scratch).

1. Quantise the grey image to L levels: q = floor(g * L / 256)   (L = GLCM_GRAY_LEVELS).
2. For an offset (d, theta) count how often level i has level j at that offset:
       C[i, j] = #{(y,x) : q[y,x] = i and q[y+dy, x+dx] = j}
   make it symmetric (C + C^T, so direction does not matter) and normalise: P = C / sum C.
3. Statistics of P (i, j = levels, mu/sigma = mean/std of the marginal):
       contrast    = sum (i-j)^2 P            local intensity variation
       homogeneity = sum P / (1 + (i-j)^2)    closeness to the diagonal
       energy      = sum P^2                  (angular second moment) uniformity
       correlation = sum (i-mu)(j-mu) P / sigma^2   linear dependency
       entropy     = -sum P log2 P            randomness
Features = 5 statistics for every distance x angle -> 5 * |D| * |A| (= 60).
"""
import numpy as np

from src import config
from src.preprocessing.preprocessing import to_gray

STATS = ["contrast", "homogeneity", "energy", "correlation", "entropy"]
# angle -> (dy, dx) for distance 1 (image y axis points down)
ANGLE_OFFSETS = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}


def quantize(gray, levels):
    return (gray.astype(np.int64) * levels) // 256


def glcm(q, dy, dx, levels):
    """Symmetric normalised co-occurrence matrix for one offset (dy, dx)."""
    H, W = q.shape
    y0, y1 = max(0, -dy), min(H, H - dy)
    x0, x1 = max(0, -dx), min(W, W - dx)
    a = q[y0:y1, x0:x1]
    b = q[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    C = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    C = C + C.T
    return C / max(C.sum(), 1.0)


def glcm_stats(P):
    L = P.shape[0]
    i, j = np.mgrid[0:L, 0:L]
    contrast = np.sum((i - j) ** 2 * P)
    homogeneity = np.sum(P / (1.0 + (i - j) ** 2))
    energy = np.sum(P ** 2)
    mu = np.sum(i * P)                         # symmetric -> mu_i = mu_j
    var = np.sum((i - mu) ** 2 * P)
    correlation = np.sum((i - mu) * (j - mu) * P) / var if var > 1e-12 else 1.0
    nz = P[P > 0]
    entropy = -np.sum(nz * np.log2(nz))
    return np.array([contrast, homogeneity, energy, correlation, entropy])


def glcm_features(rgb, distances=None, angles=None, levels=None):
    cfg = config.load("feature")
    distances = distances or cfg["GLCM_DISTANCES"]; angles = angles or cfg["GLCM_ANGLES_DEG"]
    levels = levels or cfg["GLCM_GRAY_LEVELS"]
    q = quantize(to_gray(rgb), levels)
    out = []
    for d in distances:
        for a in angles:
            dy, dx = ANGLE_OFFSETS[a]
            out.append(glcm_stats(glcm(q, dy * d, dx * d, levels)))
    return np.concatenate(out).astype(np.float32)


def glcm_names():
    cfg = config.load("feature")
    names, how = [], []
    for d in cfg["GLCM_DISTANCES"]:
        for a in cfg["GLCM_ANGLES_DEG"]:
            for s in STATS:
                names.append(f"glcm_d{d}_a{a}_{s}")
                how.append(f"{s} of the symmetric normalised GLCM, {cfg['GLCM_GRAY_LEVELS']} grey levels, distance {d}px, angle {a} deg")
    return names, how
