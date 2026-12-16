"""Family C2 - pooled, lower-dimensional HOG (from scratch).

Start from the normalised HOG blocks (n_blocks_y, n_blocks_x, b, b, bins):
 1. Average the b*b cells of each block -> one bins-vector per block
    -> array (n_blocks_y, n_blocks_x, bins).
 2. Divide the grid of blocks into HOG_POOLING_GRID x HOG_POOLING_GRID regions and take
    the MEAN (HOG_POOLING_METHOD) of the block vectors inside each region.
 3. L2-normalise the result (length 1).

Length = POOL^2 * bins (= 4*4*9 = 144), the same for any image resolution.
It keeps "which edge orientations are in which part of the image" but drops the
exact cell position, so it is smaller (144 vs 1764) and more tolerant to small
shifts and pose changes.
"""
import numpy as np

from src import config
from src.milestone1.features.handcrafted.hog import hog_blocks


def pool_regions(n, g):
    """Split range(n) into g nearly equal consecutive chunks (each at least 1 long).

    Example: n = 7, g = 4 -> [(0, 1), (1, 3), (3, 5), (5, 7)]
    """
    edges = np.linspace(0, n, g + 1)
    regions = []
    for k in range(g):
        start = int(np.floor(edges[k]))
        end = int(np.floor(edges[k + 1]))
        end = max(start + 1, end)          # never an empty chunk
        regions.append((start, end))
    return regions


def pooled_hog_features(rgb, grid=None, method=None, blocks=None):
    """rgb image -> 1-D float32 pooled-HOG vector.

    blocks : optional, already computed hog_blocks(rgb) (to avoid computing HOG twice).
    """
    settings = config.load("feature")
    if not grid:
        grid = settings["HOG_POOLING_GRID"]
    if not method:
        method = settings["HOG_POOLING_METHOD"]

    if blocks is None:
        blocks = hog_blocks(rgb)

    # Step 1: average the cells inside every block -> (n_blocks_y, n_blocks_x, bins).
    per_block = blocks.mean(axis=(2, 3))
    bins = per_block.shape[2]

    if method == "mean":
        combine = np.mean
    else:
        combine = np.max

    # Step 2: one bins-vector per region of the pooling grid.
    pooled = []
    for (y_start, y_end) in pool_regions(per_block.shape[0], grid):
        for (x_start, x_end) in pool_regions(per_block.shape[1], grid):
            region = per_block[y_start:y_end, x_start:x_end]       # some blocks
            region_vectors = region.reshape(-1, bins)               # one row per block
            pooled.append(combine(region_vectors, axis=0))          # average of the rows

    v = np.concatenate(pooled)

    # Step 3: L2-normalise (+1e-12 avoids dividing by 0 for a blank image).
    v = v / (np.linalg.norm(v) + 1e-12)
    return v.astype(np.float32)


def pooled_hog_names():
    """Name and short explanation of every number in the pooled-HOG vector (same order)."""
    settings = config.load("feature")
    grid = settings["HOG_POOLING_GRID"]
    bins = settings["HOG_ORIENTATION_BINS"]
    method = settings["HOG_POOLING_METHOD"]
    bin_width = 180 / bins
    names = []
    how = []
    for i in range(grid):
        for j in range(grid):
            for k in range(bins):
                names.append(f"phog_r{i}{j}_o{k}")
                how.append(f"{method} of block-averaged HOG at orientation "
                           f"[{k*bin_width:.0f},{(k+1)*bin_width:.0f}) deg over region ({i},{j}) "
                           f"of a {grid}x{grid} grid, then L2-normalised")
    return names, how
