"""Family A - colour statistics (from scratch).

For each of the 6 channels R, G, B, H, S, V:
    mean      mu    = (1/N) sum x
    std       sigma = sqrt((1/N) sum (x - mu)^2)
    skewness        = (1/N) sum (x - mu)^3 / sigma^3      (asymmetry)
    kurtosis        = (1/N) sum (x - mu)^4 / sigma^4 - 3  (excess: 0 for a Gaussian)
Plus an RGB_HIST_BINS-bin histogram for each of R, G, B and a HUE_HIST_BINS-bin
hue histogram, each normalised to sum 1 (so image size does not matter).
Length = 6*4 + 3*RGB_HIST_BINS + HUE_HIST_BINS  (= 24 + 48 + 18 = 90 by default).
"""
import numpy as np

from src import config
from src.preprocessing.preprocessing import to_hsv

CHANNELS = ["R", "G", "B", "H", "S", "V"]
STATS = ["mean", "std", "skew", "kurt"]


def moments(x):
    """x: 1-D float array -> (mean, std, skewness, excess kurtosis)."""
    mu = x.mean()
    d = x - mu
    sd = np.sqrt(np.mean(d ** 2))
    if sd < 1e-12:                      # flat channel: skew/kurt undefined -> 0
        return mu, 0.0, 0.0, 0.0
    return mu, sd, np.mean(d ** 3) / sd ** 3, np.mean(d ** 4) / sd ** 4 - 3.0


def norm_hist(values, bins, vmax):
    """Histogram with `bins` equal-width bins over [0, vmax), normalised to sum 1."""
    idx = np.minimum((values.astype(np.int64) * bins) // vmax, bins - 1)
    h = np.bincount(idx.ravel(), minlength=bins).astype(np.float64)
    return h / max(h.sum(), 1.0)


def color_features(rgb, rgb_bins=None, hue_bins=None):
    cfg = config.load("feature")
    rgb_bins = rgb_bins or cfg["RGB_HIST_BINS"]; hue_bins = hue_bins or cfg["HUE_HIST_BINS"]
    hsv = to_hsv(rgb)
    chans = [rgb[..., i] for i in range(3)] + [hsv[..., i] for i in range(3)]
    stats = [v for c in chans for v in moments(c.astype(np.float64).ravel())]
    hists = [norm_hist(rgb[..., i], rgb_bins, 256) for i in range(3)]
    hue = norm_hist(hsv[..., 0], hue_bins, 180)        # OpenCV hue is 0..179
    return np.concatenate([np.array(stats), *hists, hue]).astype(np.float32)


def color_names(rgb_bins=None, hue_bins=None):
    cfg = config.load("feature")
    rgb_bins = rgb_bins or cfg["RGB_HIST_BINS"]; hue_bins = hue_bins or cfg["HUE_HIST_BINS"]
    names, how = [], []
    for c in CHANNELS:
        for s in STATS:
            names.append(f"color_{c}_{s}"); how.append(f"{s} of channel {c} over all pixels")
    for c in "RGB":
        w = 256 / rgb_bins
        for b in range(rgb_bins):
            names.append(f"color_hist_{c}_bin{b:02d}")
            how.append(f"fraction of pixels with {c} in [{b*w:.0f},{(b+1)*w:.0f})")
    w = 360 / hue_bins
    for b in range(hue_bins):
        names.append(f"color_hue_bin{b:02d}")
        how.append(f"fraction of pixels with hue in [{b*w:.0f},{(b+1)*w:.0f}) degrees")
    return names, how
