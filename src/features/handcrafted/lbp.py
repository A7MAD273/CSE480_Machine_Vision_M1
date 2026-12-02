"""Family B1 - uniform Local Binary Patterns (from scratch).

For every pixel c take P neighbours on a circle of radius R:
    g_p = I(y - R sin(2 pi p / P), x + R cos(2 pi p / P))   (bilinear interpolation)
    code = sum_p s(g_p - g_c) 2^p,  s(t) = 1 if t >= 0 else 0
A pattern is *uniform* if its circular bit string has at most 2 transitions
0->1 / 1->0 (e.g. 00011100). For P = 8 there are 58 uniform patterns; every
non-uniform pattern goes into one extra bin -> P(P-1)+3 = 59 bins.
Uniform patterns are edges, corners, spots and flat areas, i.e. micro-texture
(fur, skin); they cover ~90 % of the pixels of natural images.

Feature vector = [full-image histogram (59)] + [histogram of each cell of a
GRID_ROWS x GRID_COLS grid (59 each)], every histogram normalised to sum 1.
"""
from functools import lru_cache

import numpy as np

from src import config
from src.preprocessing.preprocessing import to_gray


def transitions(code, P):
    bits = [(code >> i) & 1 for i in range(P)]
    return sum(bits[i] != bits[(i + 1) % P] for i in range(P))


@lru_cache(maxsize=None)
def uniform_lut(P):
    """Lookup table: raw code (0 .. 2^P-1) -> bin index (0 .. P(P-1)+2)
    (computed once per P and cached)"""
    codes = np.arange(2 ** P)
    bits = (codes[:, None] >> np.arange(P)) & 1
    trans = np.sum(bits != np.roll(bits, -1, axis=1), axis=1)    # circular 0/1 changes
    uniform = trans <= 2
    lut = np.full(2 ** P, int(uniform.sum()), dtype=np.int64)    # non-uniform -> last bin
    lut[uniform] = np.arange(int(uniform.sum()))
    return lut, int(uniform.sum()) + 1


def _bilinear(img, y, x):
    """Sample img at real coordinates (arrays y, x) with bilinear interpolation."""
    y0 = np.floor(y).astype(np.int64); x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, img.shape[0] - 1); x1 = np.minimum(x0 + 1, img.shape[1] - 1)
    wy = y - y0; wx = x - x0
    return (img[y0, x0] * (1 - wy) * (1 - wx) + img[y0, x1] * (1 - wy) * wx
            + img[y1, x0] * wy * (1 - wx) + img[y1, x1] * wy * wx)


def lbp_codes(gray, P=None, R=None):
    """Uniform-LBP bin index of every pixel, same size as the input (reflect padding)."""
    cfg = config.load("feature")
    P = P or cfg["LBP_NEIGHBORS"]; R = R or cfg["LBP_RADIUS"]
    pad = int(np.ceil(R)) + 1
    g = np.pad(gray.astype(np.float64), pad, mode="reflect")
    H, W = gray.shape
    yy, xx = np.mgrid[pad:pad + H, pad:pad + W].astype(np.float64)
    center = g[pad:pad + H, pad:pad + W]
    code = np.zeros((H, W), dtype=np.int64)
    for p in range(P):                               # loop over P neighbours, not pixels
        dy = -R * np.sin(2 * np.pi * p / P); dx = R * np.cos(2 * np.pi * p / P)
        dy, dx = np.round(dy, 10), np.round(dx, 10)  # exact integers for 0/90/180/270 deg
        gp = _bilinear(g, yy + dy, xx + dx)
        code |= ((gp - center) >= -1e-9).astype(np.int64) << p
    lut, _ = uniform_lut(P)
    return lut[code]


def _hist(codes, n_bins):
    h = np.bincount(codes.ravel(), minlength=n_bins).astype(np.float64)
    return h / max(h.sum(), 1.0)


def lbp_features(rgb, P=None, R=None, grid=None):
    cfg = config.load("feature")
    P = P or cfg["LBP_NEIGHBORS"]
    gr, gc = grid or (cfg["LBP_GRID_ROWS"], cfg["LBP_GRID_COLS"])
    codes = lbp_codes(to_gray(rgb), P, R)
    _, n_bins = uniform_lut(P)
    feats = [_hist(codes, n_bins)]
    H, W = codes.shape
    for i in range(gr):
        for j in range(gc):
            feats.append(_hist(codes[i * H // gr:(i + 1) * H // gr, j * W // gc:(j + 1) * W // gc], n_bins))
    return np.concatenate(feats).astype(np.float32)


def lbp_names(P=None, grid=None):
    cfg = config.load("feature")
    P = P or cfg["LBP_NEIGHBORS"]; R = cfg["LBP_RADIUS"]
    gr, gc = grid or (cfg["LBP_GRID_ROWS"], cfg["LBP_GRID_COLS"])
    _, n_bins = uniform_lut(P)
    names, how = [], []
    regions = [("full", "whole image")] + [(f"cell{i}{j}", f"grid cell row {i} col {j} of {gr}x{gc}")
                                           for i in range(gr) for j in range(gc)]
    for tag, desc in regions:
        for b in range(n_bins):
            kind = "non-uniform patterns" if b == n_bins - 1 else f"uniform pattern #{b}"
            names.append(f"lbp_{tag}_bin{b:02d}")
            how.append(f"fraction of pixels in {desc} with {kind} (P={P}, R={R})")
    return names, how
