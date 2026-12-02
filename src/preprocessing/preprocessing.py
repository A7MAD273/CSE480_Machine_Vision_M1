"""STAGE 1 - preprocessing operations, all written from scratch with NumPy.

Allowed library help (professor): image I/O, resizing (cv2.resize) and colour
conversion to grey/HSV (cv2.cvtColor). Everything else - convolution, kernels,
median, histogram, CDF mapping, stretching, normalisation - is our own code.

All functions take and return uint8 RGB images (H, W, 3) so they can be chained
in the fixed order:   resize -> filter -> contrast -> normalisation.
"""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src import config


# =============================================================================
# Helpers
# =============================================================================
def to_gray(rgb):
    """Library colour conversion (allowed): Y = 0.299 R + 0.587 G + 0.114 B."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def to_hsv(rgb):
    """Library colour conversion (allowed). OpenCV ranges: H 0..179, S and V 0..255."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def _pad(img2d, r):
    """Mirror the border by r pixels, so the filtered output keeps the input size
    (and has no black border)."""
    return np.pad(img2d, r, mode="reflect")


def to_uint8(x):
    """Round to whole numbers, keep them in 0..255, and store as 8-bit."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _apply_to_each_channel(rgb, channel_function):
    """Run channel_function on R, G and B separately and stack the results again."""
    results = []
    for c in range(3):
        results.append(channel_function(rgb[..., c]))
    return np.stack(results, axis=-1)


# =============================================================================
# Filtering (smoothing / noise removal)
# =============================================================================
def convolve2d(img2d, kernel):
    """Our own 2-D filtering (correlation):

        out[y, x] = sum over i, j of  kernel[i, j] * img[y + i - r, x + j - r]

    i.e. put the kernel on top of the pixel, multiply, and add everything up.

    sliding_window_view gives a (H, W, k, k) VIEW of all k x k windows (one window
    per pixel, no copy, no Python loop over pixels). einsum then multiplies every
    window by the kernel and sums -> one output value per pixel.
    """
    k = kernel.shape[0]
    r = k // 2                                         # radius: 3x3 kernel -> r = 1
    padded = _pad(img2d.astype(np.float64), r)
    windows = sliding_window_view(padded, (k, k))      # windows[y, x] = k x k patch
    return np.einsum("hwij,ij->hw", windows, kernel)


def mean_kernel(size):
    """Box kernel: every weight is 1/size^2 -> each pixel becomes its neighbourhood average."""
    return np.full((size, size), 1.0 / size ** 2)


def gaussian_kernel(size, sigma):
    """G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)), normalised so the weights sum to 1.

    Near pixels get big weights, far pixels small weights (smoother than the box).
    """
    r = size // 2
    axis = np.arange(-r, r + 1, dtype=np.float64)     # e.g. [-2, -1, 0, 1, 2]
    xx, yy = np.meshgrid(axis, axis)                   # x and y of every kernel cell
    g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def mean_filter(rgb, size=None):
    """Average (box) filter on each of R, G, B."""
    if not size:
        size = config.load("preprocessing")["MEAN_KERNEL_SIZE"]
    kernel = mean_kernel(size)
    filtered = _apply_to_each_channel(rgb, lambda channel: convolve2d(channel, kernel))
    return to_uint8(filtered)


def gaussian_filter(rgb, size=None, sigma=None):
    """Gaussian filter on each of R, G, B."""
    settings = config.load("preprocessing")
    if not size:
        size = settings["GAUSSIAN_KERNEL_SIZE"]
    if not sigma:
        sigma = settings["GAUSSIAN_SIGMA"]
    kernel = gaussian_kernel(size, sigma)
    filtered = _apply_to_each_channel(rgb, lambda channel: convolve2d(channel, kernel))
    return to_uint8(filtered)


def median_filter(rgb, size=None):
    """Non-linear filter: each pixel becomes the MEDIAN of its size x size window.

    One extreme (noise) pixel cannot move the median, so salt-and-pepper noise is
    removed while edges stay sharp.
    """
    if not size:
        size = config.load("preprocessing")["MEDIAN_KERNEL_SIZE"]
    r = size // 2

    def median_of_channel(channel):
        windows = sliding_window_view(_pad(channel, r), (size, size))   # (H, W, size, size)
        H, W = windows.shape[:2]
        windows_flat = windows.reshape(H, W, -1)                         # (H, W, size*size)
        return np.median(windows_flat, axis=-1)

    filtered = _apply_to_each_channel(rgb, median_of_channel)
    return to_uint8(filtered)


# =============================================================================
# Histograms and contrast
# =============================================================================
def histogram256(channel):
    """Our histogram: h[v] = number of pixels with value v, for v = 0..255.
    (np.bincount only does the counting, which the professor allows.)"""
    return np.bincount(channel.ravel(), minlength=256)


def equalize_channel(channel):
    """Histogram equalisation of one 8-bit channel.

        cdf(v) = h(0) + h(1) + ... + h(v)          (cumulative histogram)
        T(v)   = round( (cdf(v) - cdf_min) / (N - cdf_min) * 255 )

    It spreads the most frequent intensities over the whole 0..255 range, so the
    output histogram is approximately flat.
    """
    h = histogram256(channel)
    cdf = np.cumsum(h)

    # cdf_min = cdf at the darkest value that actually appears in the image.
    darkest_present_value = np.flatnonzero(h)[0]
    cdf_min = cdf[darkest_present_value]
    n_pixels = channel.size

    # Constant image (all pixels equal): nothing to equalise.
    if n_pixels == cdf_min:
        return channel.copy()

    # Look-up table T(v) for all 256 values, then replace every pixel by T(pixel).
    lut = np.rint((cdf - cdf_min) / (n_pixels - cdf_min) * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[channel]


def percentile_from_hist(h, q):
    """Smallest value v whose cumulative share of pixels reaches q % (our own percentile)."""
    cumulative_share = np.cumsum(h) / h.sum()           # goes from ~0 to 1
    target = max(q / 100.0, 1e-12)                      # q = 0 -> darkest value present
    return int(np.searchsorted(cumulative_share, target))


def stretch_channel(channel, low_pct=None, high_pct=None):
    """Linear contrast stretching:  T(v) = (v - a) / (b - a) * 255, clipped to 0..255,
    with a = low percentile and b = high percentile of the channel.

    Unlike equalisation it keeps the SHAPE of the histogram and only moves/scales it.
    """
    settings = config.load("preprocessing")
    if low_pct is None:
        low_pct = settings["STRETCH_LOW_PERCENTILE"]
    if high_pct is None:
        high_pct = settings["STRETCH_HIGH_PERCENTILE"]

    h = histogram256(channel)
    a = percentile_from_hist(h, low_pct)
    b = percentile_from_hist(h, high_pct)
    if b <= a:                       # (almost) constant channel: nothing to stretch
        return channel.copy()

    lut = (np.arange(256) - a) / (b - a) * 255.0
    lut = to_uint8(lut)
    return lut[channel]


def _on_value_channel(rgb, fn):
    """Apply an intensity transform to V (brightness) of HSV only.

    Hue (the colour of the fur) is not changed. Equalising R, G and B separately
    would create false colours.
    """
    hsv = to_hsv(rgb).copy()
    hsv[..., 2] = fn(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def hist_equalize(rgb):
    return _on_value_channel(rgb, equalize_channel)


def contrast_stretch(rgb):
    return _on_value_channel(rgb, stretch_channel)


# =============================================================================
# Intensity normalisation
# =============================================================================
def intensity_normalize(rgb, target_mean=None, target_std=None):
    """Per-image, per-channel z-score, then back to 8 bits:

        z  = (x - mean_of_image) / std_of_image
        x' = target_mean + target_std * z

    After this every image has the same channel mean and spread. This removes
    global brightness and camera-gain differences between photos.
    """
    settings = config.load("preprocessing")
    if not target_mean:
        target_mean = settings["NORM_TARGET_MEAN"]
    if not target_std:
        target_std = settings["NORM_TARGET_STD"]

    x = rgb.astype(np.float64)
    # Mean and std of each channel over all pixels -> shape (1, 1, 3).
    channel_mean = x.mean(axis=(0, 1), keepdims=True)
    channel_std = x.std(axis=(0, 1), keepdims=True)
    channel_std[channel_std == 0] = 1.0           # flat channel: avoid dividing by 0

    z = (x - channel_mean) / channel_std
    return to_uint8(target_mean + target_std * z)


# =============================================================================
# The pipeline
# =============================================================================
def _no_change(x):
    return x


# Name in the config -> function to run.
FILTERS = {"none": _no_change, "mean": mean_filter, "gaussian": gaussian_filter, "median": median_filter}
CONTRASTS = {"none": _no_change, "hist_eq": hist_equalize, "stretch": contrast_stretch}
NORMS = {"none": _no_change, "per_image": intensity_normalize}


def resize(rgb, size):
    """Library resizing (allowed). INTER_AREA averages pixels when shrinking (anti-aliasing)."""
    if rgb.shape[0] == size and rgb.shape[1] == size:
        return rgb
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def apply_pipeline(rgb, cfg):
    """Run the 4 steps in the fixed order.

    cfg example: {'resize': 128, 'filter': 'gaussian', 'contrast': 'none', 'normalisation': 'none'}
    """
    x = resize(rgb, cfg["resize"])
    x = FILTERS[cfg["filter"]](x)
    x = CONTRASTS[cfg["contrast"]](x)
    x = NORMS[cfg["normalisation"]](x)
    return x


def describe(cfg):
    """Short text of a pipeline, e.g. '128x128 + gaussian'."""
    parts = [f"{cfg['resize']}x{cfg['resize']}"]
    for step in ("filter", "contrast", "normalisation"):
        if cfg[step] != "none":
            parts.append(cfg[step])
    return " + ".join(parts)
