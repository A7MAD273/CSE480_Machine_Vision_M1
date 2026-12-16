"""Family C1 - Histogram of Oriented Gradients (HOG) with block normalisation (from scratch).

Steps (Dalal & Triggs, 2005):

 1. Gradients with the centred kernel [-1, 0, 1]:
        Gx = I(y, x+1) - I(y, x-1)        (change from left to right)
        Gy = I(y+1, x) - I(y-1, x)        (change from top to bottom)
        magnitude   m     = sqrt(Gx^2 + Gy^2)          (how strong the edge is)
        orientation theta = atan2(Gy, Gx) mod 180 deg  (which direction)
    "Unsigned" orientation: a dark->bright and a bright->dark edge count the same.

 2. Cells of HOG_CELL_SIZE x HOG_CELL_SIZE pixels. Every pixel adds its magnitude
    to a histogram with HOG_ORIENTATION_BINS bins. The vote is split linearly
    between the 2 nearest bin centres (so there is no jump when an angle crosses
    a bin border).

 3. Blocks of HOG_BLOCK_SIZE x HOG_BLOCK_SIZE cells, moving one cell at a time.
    Each block vector is L2-Hys normalised:
        v <- v / sqrt(|v|^2 + eps^2),  clip every value at 0.2,  normalise again.
    This makes the descriptor robust to local lighting / contrast changes.

 4. HOG = all block vectors one after the other.

Length = (Cy - b + 1)(Cx - b + 1) * b^2 * bins,  with Cy = H // cell
(128x128 image, cell 16, block 2, 9 bins -> 7*7*36 = 1764).
"""
import numpy as np

from src import config
from src.milestone1.preprocessing.preprocessing import to_gray


def _hog_settings(cell=None, block=None, bins=None):
    """Use the given values, or the ones from the config when they are not given."""
    settings = config.load("feature")
    if not cell:
        cell = settings["HOG_CELL_SIZE"]
    if not block:
        block = settings["HOG_BLOCK_SIZE"]
    if not bins:
        bins = settings["HOG_ORIENTATION_BINS"]
    return cell, block, bins


def gradients(gray):
    """Return Gx, Gy, magnitude and orientation (0..180 deg) of every pixel."""
    g = gray.astype(np.float64)

    # The border pixels have no left/right (or up/down) neighbour, so they stay 0.
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]      # right pixel - left pixel
    gy[1:-1, :] = g[2:, :] - g[:-2, :]      # lower pixel - upper pixel

    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    orientation = np.rad2deg(np.arctan2(gy, gx)) % 180.0    # fold 0..360 into 0..180
    return gx, gy, magnitude, orientation


def cell_histograms(gray, cell, bins):
    """Orientation histogram of every cell -> array (n_cells_y, n_cells_x, bins)."""
    _, _, magnitude, orientation = gradients(gray)

    # Number of whole cells; extra pixels at the right/bottom edge are dropped.
    n_cells_y = gray.shape[0] // cell
    n_cells_x = gray.shape[1] // cell
    magnitude = magnitude[:n_cells_y * cell, :n_cells_x * cell]
    orientation = orientation[:n_cells_y * cell, :n_cells_x * cell]

    # --- Split every vote between the two nearest bins ---------------------------
    # Bin k covers [k*width, (k+1)*width) and its centre is at (k + 0.5) * width.
    # Example with 9 bins (width 20): angle 25 -> position 0.75 -> 25 % to bin 0,
    # 75 % to bin 1.
    bin_width = 180.0 / bins
    position = orientation / bin_width - 0.5
    lower = np.floor(position).astype(np.int64)
    weight_upper = position - lower                   # share for the upper bin
    weight_lower = 1 - weight_upper                   # share for the lower bin
    lower_bin = lower % bins                          # % bins wraps 180 deg back to 0
    upper_bin = (lower + 1) % bins

    # --- Which cell does each pixel belong to? -----------------------------------
    pixel_y, pixel_x = np.indices(magnitude.shape)
    cell_number = (pixel_y // cell) * n_cells_x + (pixel_x // cell)

    # --- Add up the votes ---------------------------------------------------------
    # Every (cell, bin) pair gets one number: cell_number * bins + bin.
    # np.bincount with weights adds the weights of all pixels with the same number.
    total_slots = n_cells_y * n_cells_x * bins
    votes_lower = np.bincount((cell_number * bins + lower_bin).ravel(),
                              weights=(magnitude * weight_lower).ravel(),
                              minlength=total_slots)
    votes_upper = np.bincount((cell_number * bins + upper_bin).ravel(),
                              weights=(magnitude * weight_upper).ravel(),
                              minlength=total_slots)
    histograms = votes_lower + votes_upper
    return histograms.reshape(n_cells_y, n_cells_x, bins)


def l2_hys(v, eps=1e-6, clip=0.2):
    """L2-Hys normalisation along the last axis: normalise, clip at 0.2, normalise again."""
    v = v / np.sqrt(np.sum(v ** 2, axis=-1, keepdims=True) + eps ** 2)
    v = np.minimum(v, clip)      # no single orientation can dominate the block
    v = v / np.sqrt(np.sum(v ** 2, axis=-1, keepdims=True) + eps ** 2)
    return v


def block_tensor(cells, block):
    """Group cells into overlapping blocks and normalise each block.

    cells : (n_cells_y, n_cells_x, bins)
    Returns (n_blocks_y, n_blocks_x, block, block, bins); blocks move by 1 cell.
    """
    n_cells_y, n_cells_x, bins = cells.shape
    n_blocks_y = n_cells_y - block + 1
    n_blocks_x = n_cells_x - block + 1

    # Copy the block x block cells of every block into one array.
    blocks = np.zeros((n_blocks_y, n_blocks_x, block, block, bins), dtype=cells.dtype)
    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            blocks[by, bx] = cells[by:by + block, bx:bx + block]

    # Normalise every block as ONE long vector (block * block * bins numbers).
    flat = blocks.reshape(n_blocks_y, n_blocks_x, -1)
    flat = l2_hys(flat)
    return flat.reshape(n_blocks_y, n_blocks_x, block, block, bins)


def hog_blocks(rgb, cell=None, block=None, bins=None):
    """rgb image -> normalised HOG blocks (n_blocks_y, n_blocks_x, block, block, bins)."""
    cell, block, bins = _hog_settings(cell, block, bins)
    cells = cell_histograms(to_gray(rgb), cell, bins)
    return block_tensor(cells, block)


def hog_features(rgb, cell=None, block=None, bins=None):
    """rgb image -> 1-D float32 HOG vector."""
    return hog_blocks(rgb, cell, block, bins).ravel().astype(np.float32)


def hog_dim(size, cell=None, block=None, bins=None):
    """Length of the HOG vector for a size x size image."""
    cell, block, bins = _hog_settings(cell, block, bins)
    n_blocks = size // cell - block + 1
    return n_blocks * n_blocks * block * block * bins


def hog_names(size):
    """Name and short explanation of every number in the HOG vector (same order)."""
    cell, block, bins = _hog_settings()
    n_blocks = size // cell - block + 1
    bin_width = 180 / bins
    names = []
    how = []
    for by in range(n_blocks):
        for bx in range(n_blocks):
            for cy in range(block):
                for cx in range(block):
                    for k in range(bins):
                        names.append(f"hog_b{by}_{bx}_c{cy}{cx}_o{k}")
                        how.append(f"L2-Hys normalised gradient energy at orientation "
                                   f"[{k*bin_width:.0f},{(k+1)*bin_width:.0f}) deg in cell "
                                   f"({by+cy},{bx+cx}) of block ({by},{bx}); "
                                   f"cell {cell}px, block {block}x{block}")
    return names, how


def hog_visual(rgb, cell=None, bins=None):
    """Picture of the cell histograms (only for figures, not used as a feature).

    In every cell we draw one short line per orientation bin. The line brightness
    is the bin value, and the line is drawn perpendicular to the gradient
    (i.e. along the edge). Returns a float image the size of the input.
    """
    cell, _, bins = _hog_settings(cell, None, bins)
    cells = cell_histograms(to_gray(rgb), cell, bins)
    cells = cells / (cells.max() + 1e-12)          # scale to 0..1

    H, W = rgb.shape[:2]
    picture = np.zeros((H, W))
    half_length = cell / 2 - 1
    steps_along_line = np.linspace(-half_length, half_length, 2 * cell)

    for i in range(cells.shape[0]):
        for j in range(cells.shape[1]):
            centre_y = i * cell + cell / 2
            centre_x = j * cell + cell / 2
            for k in range(bins):
                # Bin centre angle + 90 deg = direction of the edge.
                theta = np.deg2rad((k + 0.5) * 180 / bins + 90)
                ys = np.clip(np.rint(centre_y - steps_along_line * np.sin(theta)).astype(int), 0, H - 1)
                xs = np.clip(np.rint(centre_x + steps_along_line * np.cos(theta)).astype(int), 0, W - 1)
                picture[ys, xs] = np.maximum(picture[ys, xs], cells[i, j, k])
    return picture
