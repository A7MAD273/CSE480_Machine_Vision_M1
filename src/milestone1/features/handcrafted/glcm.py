"""Family B2 - Grey-Level Co-occurrence Matrix (GLCM) statistics (from scratch).

Step 1. Quantise the grey image to L levels:  q = floor(g * L / 256)   (L = GLCM_GRAY_LEVELS)
        e.g. L = 8 -> grey 0..31 becomes 0, 32..63 becomes 1, ... 224..255 becomes 7.

Step 2. Pick an offset (distance d, angle theta). Count how often a pixel with level i
        has a neighbour with level j at that offset:
            C[i, j] = number of pixel pairs (y, x) with q[y, x] = i and q[y+dy, x+dx] = j
        Make it symmetric (C + C^T, so left->right and right->left count the same)
        and normalise it to a probability table:  P = C / sum(C).

Step 3. Summarise P with 5 numbers (i, j = grey levels; mu, sigma = mean/std of the levels):
            contrast    = sum (i-j)^2 P               how much neighbours differ
            homogeneity = sum P / (1 + (i-j)^2)       how close P is to the diagonal
            energy      = sum P^2                     (angular second moment) uniformity
            correlation = sum (i-mu)(j-mu) P / sigma^2   linear dependency of neighbours
            entropy     = -sum P log2 P               randomness

Features = 5 statistics for every distance x angle -> 5 * |D| * |A| (= 60).
"""
import numpy as np

from src import config
from src.milestone1.preprocessing.preprocessing import to_gray

STATS = ["contrast", "homogeneity", "energy", "correlation", "entropy"]

# Angle -> step (dy, dx) for distance 1. The image y axis points DOWN,
# so "up" (90 degrees) is dy = -1.
ANGLE_OFFSETS = {
    0: (0, 1),       # right
    45: (-1, 1),     # up-right
    90: (-1, 0),     # up
    135: (-1, -1),   # up-left
}


def quantize(gray, levels):
    """Map grey values 0..255 to levels 0..levels-1."""
    return (gray.astype(np.int64) * levels) // 256


def glcm(q, dy, dx, levels):
    """Symmetric, normalised co-occurrence matrix for one offset (dy, dx)."""
    H, W = q.shape

    # Choose the rows/columns where BOTH the pixel and its neighbour are inside the image.
    y_start = max(0, -dy)
    y_end = min(H, H - dy)
    x_start = max(0, -dx)
    x_end = min(W, W - dx)

    # first_pixels[y, x] and neighbour_pixels[y, x] are a pair at offset (dy, dx).
    first_pixels = q[y_start:y_end, x_start:x_end]
    neighbour_pixels = q[y_start + dy:y_end + dy, x_start + dx:x_end + dx]

    # Count every pair (i, j). Trick: the pair (i, j) gets one number i*levels + j,
    # so one bincount counts all pairs at once. Then reshape to a levels x levels table.
    pair_numbers = (first_pixels * levels + neighbour_pixels).ravel()
    counts = np.bincount(pair_numbers, minlength=levels * levels)
    C = counts.reshape(levels, levels).astype(np.float64)

    # Symmetric: count (i, j) and (j, i) together.
    C = C + C.T

    # Normalise so all cells sum to 1.
    return C / max(C.sum(), 1.0)


def glcm_stats(P):
    """The 5 statistics of a normalised GLCM P."""
    L = P.shape[0]
    # i[a, b] = a (row level), j[a, b] = b (column level)
    i, j = np.mgrid[0:L, 0:L]

    contrast = np.sum((i - j) ** 2 * P)
    homogeneity = np.sum(P / (1.0 + (i - j) ** 2))
    energy = np.sum(P ** 2)

    # P is symmetric, so the mean (and variance) of i equals that of j.
    mu = np.sum(i * P)
    variance = np.sum((i - mu) ** 2 * P)
    if variance > 1e-12:
        correlation = np.sum((i - mu) * (j - mu) * P) / variance
    else:
        correlation = 1.0          # flat image: define correlation as 1

    # Entropy only over the non-zero cells (0 * log 0 is taken as 0).
    nonzero = P[P > 0]
    entropy = -np.sum(nonzero * np.log2(nonzero))

    return np.array([contrast, homogeneity, energy, correlation, entropy])


def glcm_features(rgb, distances=None, angles=None, levels=None):
    """rgb image -> 1-D float32 vector of GLCM statistics."""
    settings = config.load("feature")
    if not distances:
        distances = settings["GLCM_DISTANCES"]
    if not angles:
        angles = settings["GLCM_ANGLES_DEG"]
    if not levels:
        levels = settings["GLCM_GRAY_LEVELS"]

    q = quantize(to_gray(rgb), levels)

    all_stats = []
    for d in distances:
        for angle in angles:
            step_y, step_x = ANGLE_OFFSETS[angle]
            P = glcm(q, step_y * d, step_x * d, levels)
            all_stats.append(glcm_stats(P))

    return np.concatenate(all_stats).astype(np.float32)


def glcm_names():
    """Name and short explanation of every number in the GLCM vector (same order)."""
    settings = config.load("feature")
    levels = settings["GLCM_GRAY_LEVELS"]
    names = []
    how = []
    for d in settings["GLCM_DISTANCES"]:
        for angle in settings["GLCM_ANGLES_DEG"]:
            for stat in STATS:
                names.append(f"glcm_d{d}_a{angle}_{stat}")
                how.append(f"{stat} of the symmetric normalised GLCM, {levels} grey levels, "
                           f"distance {d}px, angle {angle} deg")
    return names, how
