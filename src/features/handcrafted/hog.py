"""Family C1 - Histogram of Oriented Gradients with block normalisation (from scratch).

Steps (Dalal & Triggs, 2005):
 1. Gradients with the centred kernel [-1, 0, 1]:
        Gx = I(y, x+1) - I(y, x-1),   Gy = I(y+1, x) - I(y-1, x)
        magnitude m = sqrt(Gx^2 + Gy^2),  orientation theta = atan2(Gy, Gx) mod 180 deg
    (unsigned orientation: a dark->bright and a bright->dark edge count the same).
 2. Cells of HOG_CELL_SIZE x HOG_CELL_SIZE pixels: each pixel adds its magnitude to an
    HOG_ORIENTATION_BINS histogram; the vote is split linearly between the 2 nearest
    bin centres (avoids jumps when an angle crosses a bin border).
 3. Blocks of HOG_BLOCK_SIZE x HOG_BLOCK_SIZE cells, sliding by one cell. Each block
    vector is L2-Hys normalised: v <- v / sqrt(|v|^2 + eps^2), clip at 0.2, normalise
    again. This makes the descriptor robust to local lighting/contrast.
 4. HOG = concatenation of all block vectors.
Length = (Cy - b + 1)(Cx - b + 1) * b^2 * bins, Cy = H // cell
(128x128, cell 16, block 2, 9 bins -> 7*7*36 = 1764).
"""
import numpy as np

from src import config
from src.preprocessing.preprocessing import to_gray


def gradients(gray):
    g = gray.astype(np.float64)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    return gx, gy, mag, ang


def cell_histograms(gray, cell, bins):
    """(n_cells_y, n_cells_x, bins) orientation histograms."""
    _, _, mag, ang = gradients(gray)
    ncy, ncx = gray.shape[0] // cell, gray.shape[1] // cell
    mag = mag[:ncy * cell, :ncx * cell]; ang = ang[:ncy * cell, :ncx * cell]
    width = 180.0 / bins
    pos = ang / width - 0.5                     # bin centres at (k + 0.5) * width
    lo = np.floor(pos).astype(np.int64)
    w_hi = pos - lo
    lo_bin, hi_bin = lo % bins, (lo + 1) % bins
    yy, xx = np.indices(mag.shape)
    cid = (yy // cell) * ncx + (xx // cell)
    n = ncy * ncx * bins
    h = (np.bincount((cid * bins + lo_bin).ravel(), weights=(mag * (1 - w_hi)).ravel(), minlength=n)
         + np.bincount((cid * bins + hi_bin).ravel(), weights=(mag * w_hi).ravel(), minlength=n))
    return h.reshape(ncy, ncx, bins)


def l2_hys(v, eps=1e-6, clip=0.2):
    v = v / np.sqrt(np.sum(v ** 2, axis=-1, keepdims=True) + eps ** 2)
    v = np.minimum(v, clip)
    return v / np.sqrt(np.sum(v ** 2, axis=-1, keepdims=True) + eps ** 2)


def block_tensor(cells, block):
    """(nby, nbx, block, block, bins) normalised blocks (stride = 1 cell)."""
    ncy, ncx, bins = cells.shape
    nby, nbx = ncy - block + 1, ncx - block + 1
    b = np.stack([np.stack([cells[i:i + nby, j:j + nbx] for j in range(block)], axis=2)
                  for i in range(block)], axis=2)            # (nby, nbx, block, block, bins)
    flat = l2_hys(b.reshape(nby, nbx, -1))
    return flat.reshape(nby, nbx, block, block, bins)


def hog_blocks(rgb, cell=None, block=None, bins=None):
    cfg = config.load("feature")
    cell = cell or cfg["HOG_CELL_SIZE"]; block = block or cfg["HOG_BLOCK_SIZE"]
    bins = bins or cfg["HOG_ORIENTATION_BINS"]
    return block_tensor(cell_histograms(to_gray(rgb), cell, bins), block)


def hog_features(rgb, cell=None, block=None, bins=None):
    return hog_blocks(rgb, cell, block, bins).ravel().astype(np.float32)


def hog_dim(size, cell=None, block=None, bins=None):
    cfg = config.load("feature")
    cell = cell or cfg["HOG_CELL_SIZE"]; block = block or cfg["HOG_BLOCK_SIZE"]
    bins = bins or cfg["HOG_ORIENTATION_BINS"]
    nb = size // cell - block + 1
    return nb * nb * block * block * bins


def hog_names(size):
    cfg = config.load("feature")
    cell, block, bins = cfg["HOG_CELL_SIZE"], cfg["HOG_BLOCK_SIZE"], cfg["HOG_ORIENTATION_BINS"]
    nb = size // cell - block + 1
    names, how = [], []
    w = 180 / bins
    for by in range(nb):
        for bx in range(nb):
            for cy in range(block):
                for cx in range(block):
                    for k in range(bins):
                        names.append(f"hog_b{by}_{bx}_c{cy}{cx}_o{k}")
                        how.append(f"L2-Hys normalised gradient energy at orientation [{k*w:.0f},{(k+1)*w:.0f}) deg in cell ({by+cy},{bx+cx}) of block ({by},{bx}); cell {cell}px, block {block}x{block}")
    return names, how


def hog_visual(rgb, cell=None, bins=None):
    """Picture of the cell histograms: in every cell a line per orientation, with
    length proportional to the bin value, drawn perpendicular to the gradient (i.e.
    along the edge). Returns a float image the size of the input."""
    cfg = config.load("feature")
    cell = cell or cfg["HOG_CELL_SIZE"]; bins = bins or cfg["HOG_ORIENTATION_BINS"]
    cells = cell_histograms(to_gray(rgb), cell, bins)
    cells = cells / (cells.max() + 1e-12)
    H, W = rgb.shape[:2]
    out = np.zeros((H, W))
    r = cell / 2 - 1
    t = np.linspace(-r, r, 2 * cell)
    for i in range(cells.shape[0]):
        for j in range(cells.shape[1]):
            cy, cx = i * cell + cell / 2, j * cell + cell / 2
            for k in range(bins):
                theta = np.deg2rad((k + 0.5) * 180 / bins + 90)       # edge direction
                ys = np.clip(np.rint(cy - t * np.sin(theta)).astype(int), 0, H - 1)
                xs = np.clip(np.rint(cx + t * np.cos(theta)).astype(int), 0, W - 1)
                out[ys, xs] = np.maximum(out[ys, xs], cells[i, j, k])
    return out
