"""STAGE 1 - preprocessing operations, all written from scratch with NumPy.

Allowed library help (professor): image I/O, resizing (cv2.resize) and colour
conversion to grey/HSV (cv2.cvtColor). Everything else - convolution, kernels,
median, histogram, CDF mapping, stretching, normalisation - is our own code.

All functions take and return uint8 RGB images (H, W, 3) so they can be chained
in the fixed order: resize -> filter -> contrast -> normalisation.
"""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src import config


# ----------------------------------------------------------------- helpers
def to_gray(rgb):
    """Library colour conversion (allowed): Y = 0.299 R + 0.587 G + 0.114 B."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def to_hsv(rgb):
    """Library colour conversion (allowed). OpenCV ranges: H 0..179, S,V 0..255."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def _pad(img2d, r):
    """Reflect padding so the output keeps the input size (no black border)."""
    return np.pad(img2d, r, mode="reflect")


def to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- filtering
def convolve2d(img2d, kernel):
    """Our own 2-D correlation: out[y,x] = sum_ij kernel[i,j] * img[y+i-r, x+j-r].
    sliding_window_view builds a (H, W, k, k) *view* of all k x k windows (no copy,
    no Python loop over pixels); einsum multiplies every window by the kernel."""
    k = kernel.shape[0]
    r = k // 2
    win = sliding_window_view(_pad(img2d.astype(np.float64), r), (k, k))
    return np.einsum("hwij,ij->hw", win, kernel)


def mean_kernel(size):
    """Box kernel: every weight 1/size^2 -> replaces a pixel by its neighbourhood average."""
    return np.full((size, size), 1.0 / size ** 2)


def gaussian_kernel(size, sigma):
    """G(x,y) = exp(-(x^2+y^2) / (2 sigma^2)), normalised so the weights sum to 1."""
    r = size // 2
    ax = np.arange(-r, r + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def mean_filter(rgb, size=None):
    size = size or config.load("preprocessing")["MEAN_KERNEL_SIZE"]
    k = mean_kernel(size)
    return to_uint8(np.stack([convolve2d(rgb[..., c], k) for c in range(3)], axis=-1))


def gaussian_filter(rgb, size=None, sigma=None):
    cfg = config.load("preprocessing")
    size = size or cfg["GAUSSIAN_KERNEL_SIZE"]; sigma = sigma or cfg["GAUSSIAN_SIGMA"]
    k = gaussian_kernel(size, sigma)
    return to_uint8(np.stack([convolve2d(rgb[..., c], k) for c in range(3)], axis=-1))


def median_filter(rgb, size=None):
    """Non-linear: each pixel becomes the median of its size x size window.
    One extreme (noise) pixel cannot move the median, so edges stay sharp."""
    size = size or config.load("preprocessing")["MEDIAN_KERNEL_SIZE"]
    r = size // 2
    out = []
    for c in range(3):
        win = sliding_window_view(_pad(rgb[..., c], r), (size, size))
        out.append(np.median(win.reshape(*win.shape[:2], -1), axis=-1))
    return to_uint8(np.stack(out, axis=-1))


# ----------------------------------------------------------------- histograms / contrast
def histogram256(channel):
    """Our histogram: h[v] = number of pixels with value v, v = 0..255.
    (np.bincount only does the counting, which the professor allows.)"""
    return np.bincount(channel.ravel(), minlength=256)


def equalize_channel(channel):
    """Histogram equalisation:
        cdf(v) = sum_{u<=v} h(u)
        T(v)   = round( (cdf(v) - cdf_min) / (N - cdf_min) * 255 )
    Spreads the most frequent intensities over the whole 0..255 range, so the
    output histogram is approximately flat."""
    h = histogram256(channel)
    cdf = np.cumsum(h)
    cdf_min = cdf[np.flatnonzero(h)[0]]
    n = channel.size
    if n == cdf_min:                       # constant image: nothing to equalise
        return channel.copy()
    lut = np.rint((cdf - cdf_min) / (n - cdf_min) * 255.0)
    return np.clip(lut, 0, 255).astype(np.uint8)[channel]


def percentile_from_hist(h, q):
    """Smallest value v whose cumulative share reaches q % (our own percentile)."""
    cdf = np.cumsum(h) / h.sum()
    return int(np.searchsorted(cdf, max(q / 100.0, 1e-12)))   # q=0 -> darkest value present


def stretch_channel(channel, low_pct=None, high_pct=None):
    """Contrast stretching (linear): T(v) = (v - a) / (b - a) * 255, clipped,
    with a, b = low/high percentiles. Unlike equalisation it keeps the SHAPE of
    the histogram and only moves/scales it."""
    cfg = config.load("preprocessing")
    low_pct = cfg["STRETCH_LOW_PERCENTILE"] if low_pct is None else low_pct
    high_pct = cfg["STRETCH_HIGH_PERCENTILE"] if high_pct is None else high_pct
    h = histogram256(channel)
    a, b = percentile_from_hist(h, low_pct), percentile_from_hist(h, high_pct)
    if b <= a:
        return channel.copy()
    lut = (np.arange(256) - a) / (b - a) * 255.0
    return to_uint8(lut)[channel]


def _on_value_channel(rgb, fn):
    """Apply an intensity transform to V of HSV only, so hue (the colour of the
    fur) is not changed - equalising R, G, B separately would create false colours."""
    hsv = to_hsv(rgb).copy()
    hsv[..., 2] = fn(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def hist_equalize(rgb):
    return _on_value_channel(rgb, equalize_channel)


def contrast_stretch(rgb):
    return _on_value_channel(rgb, stretch_channel)


# ----------------------------------------------------------------- normalisation
def intensity_normalize(rgb, target_mean=None, target_std=None):
    """Per-image, per-channel z-score then back to 8 bits:
        z = (x - mean_img) / std_img ;  x' = target_mean + target_std * z
    After this every image has the same channel mean and spread, which removes
    global brightness and camera-gain differences between photos."""
    cfg = config.load("preprocessing")
    tm = target_mean or cfg["NORM_TARGET_MEAN"]; ts = target_std or cfg["NORM_TARGET_STD"]
    x = rgb.astype(np.float64)
    mu = x.mean(axis=(0, 1), keepdims=True)
    sd = x.std(axis=(0, 1), keepdims=True)
    sd[sd == 0] = 1.0
    return to_uint8(tm + ts * (x - mu) / sd)


# ----------------------------------------------------------------- pipeline
FILTERS = {"none": lambda x: x, "mean": mean_filter, "gaussian": gaussian_filter, "median": median_filter}
CONTRASTS = {"none": lambda x: x, "hist_eq": hist_equalize, "stretch": contrast_stretch}
NORMS = {"none": lambda x: x, "per_image": intensity_normalize}


def resize(rgb, size):
    """Library resizing (allowed). INTER_AREA averages pixels when shrinking (anti-aliasing)."""
    if rgb.shape[0] == size and rgb.shape[1] == size:
        return rgb
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def apply_pipeline(rgb, cfg):
    """cfg = {'resize': 128, 'filter': 'gaussian', 'contrast': 'none', 'normalisation': 'none'}"""
    x = resize(rgb, cfg["resize"])
    x = FILTERS[cfg["filter"]](x)
    x = CONTRASTS[cfg["contrast"]](x)
    x = NORMS[cfg["normalisation"]](x)
    return x


def describe(cfg):
    parts = [f"{cfg['resize']}x{cfg['resize']}"]
    for k in ("filter", "contrast", "normalisation"):
        if cfg[k] != "none":
            parts.append(cfg[k])
    return " + ".join(parts)
