"""Family B1 - uniform Local Binary Patterns (LBP), from scratch.

The idea
--------
For every pixel c (the centre) take P neighbours on a circle of radius R around it:
    g_p = I(y - R sin(2 pi p / P),  x + R cos(2 pi p / P))      p = 0 .. P-1
(the points are usually between pixels, so we read them with bilinear interpolation).

Compare each neighbour with the centre and write a 1 if it is brighter or equal, else 0:
    code = sum over p of  s(g_p - g_c) * 2^p,      s(t) = 1 if t >= 0 else 0
So every pixel gets a P-bit number (for P = 8: a number 0..255).

Uniform patterns
----------------
A pattern is "uniform" if, going around the circle, the bits change (0->1 or 1->0)
at most 2 times, e.g. 00011100. These are edges, corners, spots and flat areas,
i.e. micro-texture (fur, skin), and they cover ~90 % of the pixels of natural images.
For P = 8 there are 58 uniform patterns. All the other (non-uniform) patterns share
ONE extra bin -> 58 + 1 = 59 bins  (in general P(P-1) + 3).

Feature vector
--------------
[histogram of the whole image (59)] + [histogram of each cell of a
GRID_ROWS x GRID_COLS grid (59 each)]. Every histogram is normalised to sum 1.
"""
from functools import lru_cache

import numpy as np

from src import config
from src.milestone1.preprocessing.preprocessing import to_gray


def transitions(code, P):
    """How many times the bits change when we go once around the circle."""
    bits = [(code >> i) & 1 for i in range(P)]      # the P bits of the code
    changes = 0
    for i in range(P):
        next_i = (i + 1) % P                        # after the last bit comes bit 0 again
        if bits[i] != bits[next_i]:
            changes += 1
    return changes


@lru_cache(maxsize=None)
def uniform_lut(P):
    """Look-up table: raw code (0 .. 2^P - 1) -> bin number (0 .. P(P-1)+2).

    Uniform codes get their own bin (0, 1, 2, ... in increasing code order);
    all non-uniform codes get the LAST bin.
    Returns (lut, number_of_bins). Computed once per P and remembered (lru_cache).
    """
    all_codes = np.arange(2 ** P)

    # bits[code, i] = bit i of that code
    bits = (all_codes[:, None] >> np.arange(P)) & 1

    # Number of 0/1 changes around the circle for every code.
    # np.roll(..., -1) shifts the bits by one, so we compare bit i with bit i+1.
    changes = np.sum(bits != np.roll(bits, -1, axis=1), axis=1)
    is_uniform = changes <= 2
    number_of_uniform = int(is_uniform.sum())

    # Start with every code in the "non-uniform" bin (the last one) ...
    lut = np.full(2 ** P, number_of_uniform, dtype=np.int64)
    # ... then give each uniform code its own bin 0, 1, 2, ...
    lut[is_uniform] = np.arange(number_of_uniform)

    number_of_bins = number_of_uniform + 1
    return lut, number_of_bins


def _bilinear(img, y, x):
    """Read img at non-integer positions (arrays y, x) with bilinear interpolation.

    The value is a weighted average of the 4 surrounding pixels; the closer pixel
    gets the bigger weight.
    """
    # The pixel above-left of the point, and the one below-right (kept inside the image).
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, img.shape[0] - 1)
    x1 = np.minimum(x0 + 1, img.shape[1] - 1)

    # How far the point is from (y0, x0), between 0 and 1.
    wy = y - y0
    wx = x - x0

    top_left = img[y0, x0] * (1 - wy) * (1 - wx)
    top_right = img[y0, x1] * (1 - wy) * wx
    bottom_left = img[y1, x0] * wy * (1 - wx)
    bottom_right = img[y1, x1] * wy * wx
    return top_left + top_right + bottom_left + bottom_right


def lbp_codes(gray, P=None, R=None):
    """Uniform-LBP bin number of every pixel. Output has the same size as `gray`."""
    settings = config.load("feature")
    if not P:
        P = settings["LBP_NEIGHBORS"]
    if not R:
        R = settings["LBP_RADIUS"]

    # Pad the image (mirror the border) so border pixels also have P neighbours.
    pad = int(np.ceil(R)) + 1
    padded = np.pad(gray.astype(np.float64), pad, mode="reflect")
    H, W = gray.shape

    # yy[y, x] = y and xx[y, x] = x for every original pixel, in padded coordinates.
    yy, xx = np.mgrid[pad:pad + H, pad:pad + W].astype(np.float64)
    center = padded[pad:pad + H, pad:pad + W]

    code = np.zeros((H, W), dtype=np.int64)

    # Loop over the P neighbours (8 steps), NOT over the pixels:
    # each step handles all pixels of the image at once.
    for p in range(P):
        # Position of neighbour p on the circle.
        angle = 2 * np.pi * p / P
        dy = -R * np.sin(angle)
        dx = R * np.cos(angle)
        # Rounding makes 0/90/180/270 degrees exact integers (no 1e-16 noise).
        dy = np.round(dy, 10)
        dx = np.round(dx, 10)

        neighbour_values = _bilinear(padded, yy + dy, xx + dx)

        # Bit p = 1 if the neighbour is >= centre (small tolerance for rounding).
        bit = ((neighbour_values - center) >= -1e-9).astype(np.int64)
        code |= bit << p          # put the bit in position p

    # Turn the raw codes (0..255) into uniform-LBP bins (0..58).
    lut, _ = uniform_lut(P)
    return lut[code]


def _hist(codes, n_bins):
    """Normalised histogram of bin numbers (sums to 1)."""
    counts = np.bincount(codes.ravel(), minlength=n_bins).astype(np.float64)
    return counts / max(counts.sum(), 1.0)


def lbp_features(rgb, P=None, R=None, grid=None):
    """rgb image -> 1-D float32 LBP vector (whole-image histogram + one per grid cell)."""
    settings = config.load("feature")
    if not P:
        P = settings["LBP_NEIGHBORS"]
    if grid:
        grid_rows, grid_cols = grid
    else:
        grid_rows, grid_cols = settings["LBP_GRID_ROWS"], settings["LBP_GRID_COLS"]

    codes = lbp_codes(to_gray(rgb), P, R)
    _, n_bins = uniform_lut(P)

    # Histogram of the whole image first.
    histograms = [_hist(codes, n_bins)]

    # Then one histogram per grid cell, row by row. This keeps WHERE the texture is.
    H, W = codes.shape
    for row in range(grid_rows):
        for col in range(grid_cols):
            top = row * H // grid_rows
            bottom = (row + 1) * H // grid_rows
            left = col * W // grid_cols
            right = (col + 1) * W // grid_cols
            cell = codes[top:bottom, left:right]
            histograms.append(_hist(cell, n_bins))

    return np.concatenate(histograms).astype(np.float32)


def lbp_names(P=None, grid=None):
    """Name and short explanation of every number in the LBP vector (same order)."""
    settings = config.load("feature")
    if not P:
        P = settings["LBP_NEIGHBORS"]
    R = settings["LBP_RADIUS"]
    if grid:
        grid_rows, grid_cols = grid
    else:
        grid_rows, grid_cols = settings["LBP_GRID_ROWS"], settings["LBP_GRID_COLS"]
    _, n_bins = uniform_lut(P)

    # The regions in the same order as lbp_features: whole image, then the cells.
    regions = [("full", "whole image")]
    for i in range(grid_rows):
        for j in range(grid_cols):
            regions.append((f"cell{i}{j}", f"grid cell row {i} col {j} of {grid_rows}x{grid_cols}"))

    names = []
    how = []
    for tag, description in regions:
        for b in range(n_bins):
            if b == n_bins - 1:
                kind = "non-uniform patterns"
            else:
                kind = f"uniform pattern #{b}"
            names.append(f"lbp_{tag}_bin{b:02d}")
            how.append(f"fraction of pixels in {description} with {kind} (P={P}, R={R})")
    return names, how
