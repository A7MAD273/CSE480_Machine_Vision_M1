"""Family C2 - pooled, lower-dimensional HOG (from scratch).

Start from the normalised HOG blocks (nby, nbx, b, b, bins):
 1. average the b*b cells of each block -> one bins-vector per block (nby, nbx, bins);
 2. divide the block grid into HOG_POOLING_GRID x HOG_POOLING_GRID regions and take
    the MEAN (HOG_POOLING_METHOD) of the block vectors in each region;
 3. L2-normalise the result.
Length = POOL^2 * bins (= 4*4*9 = 144), independent of the image resolution.
It keeps "which edge orientations are present in which part of the image" but
drops the exact cell position, so it is smaller (144 vs 1764) and more tolerant
to small shifts and pose changes.
"""
import numpy as np

from src import config
from src.features.handcrafted.hog import hog_blocks


def pool_regions(n, g):
    """Split range(n) into g nearly equal consecutive chunks (each at least 1)."""
    edges = np.linspace(0, n, g + 1)
    return [(int(np.floor(edges[k])), max(int(np.floor(edges[k])) + 1, int(np.floor(edges[k + 1]))))
            for k in range(g)]


def pooled_hog_features(rgb, grid=None, method=None, blocks=None):
    cfg = config.load("feature")
    grid = grid or cfg["HOG_POOLING_GRID"]; method = method or cfg["HOG_POOLING_METHOD"]
    B = hog_blocks(rgb) if blocks is None else blocks
    per_block = B.mean(axis=(2, 3))                       # (nby, nbx, bins)
    reduce = np.mean if method == "mean" else np.max
    out = []
    for (y0, y1) in pool_regions(per_block.shape[0], grid):
        for (x0, x1) in pool_regions(per_block.shape[1], grid):
            out.append(reduce(per_block[y0:y1, x0:x1].reshape(-1, per_block.shape[2]), axis=0))
    v = np.concatenate(out)
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


def pooled_hog_names():
    cfg = config.load("feature")
    g, bins = cfg["HOG_POOLING_GRID"], cfg["HOG_ORIENTATION_BINS"]
    w = 180 / bins
    names, how = [], []
    for i in range(g):
        for j in range(g):
            for k in range(bins):
                names.append(f"phog_r{i}{j}_o{k}")
                how.append(f"{cfg['HOG_POOLING_METHOD']} of block-averaged HOG at orientation [{k*w:.0f},{(k+1)*w:.0f}) deg over region ({i},{j}) of a {g}x{g} grid, then L2-normalised")
    return names, how
