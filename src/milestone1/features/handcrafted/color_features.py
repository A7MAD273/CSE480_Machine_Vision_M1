"""Family A - colour statistics (from scratch).

For each of the 6 channels R, G, B, H, S, V we compute 4 numbers over all pixels x:
    mean      mu    = (1/N) sum x
    std       sigma = sqrt((1/N) sum (x - mu)^2)
    skewness        = (1/N) sum (x - mu)^3 / sigma^3      (asymmetry of the distribution)
    kurtosis        = (1/N) sum (x - mu)^4 / sigma^4 - 3  ("excess": 0 for a Gaussian)

Then histograms (each normalised to sum 1, so the image size does not matter):
    RGB_HIST_BINS bins for each of R, G, B
    HUE_HIST_BINS bins for the hue H

Length = 6*4 + 3*RGB_HIST_BINS + HUE_HIST_BINS  (= 24 + 48 + 18 = 90 by default).
"""
import numpy as np

from src import config
from src.milestone1.preprocessing.preprocessing import to_hsv

CHANNELS = ["R", "G", "B", "H", "S", "V"]
STATS = ["mean", "std", "skew", "kurt"]


def moments(x):
    """x: 1-D float array of pixel values -> (mean, std, skewness, excess kurtosis)."""
    mean = x.mean()
    deviations = x - mean                       # x - mu for every pixel
    std = np.sqrt(np.mean(deviations ** 2))

    # A flat channel (all pixels equal) has std = 0. Skewness and kurtosis would
    # divide by 0, so we define them as 0.
    if std < 1e-12:
        return mean, 0.0, 0.0, 0.0

    skewness = np.mean(deviations ** 3) / std ** 3
    kurtosis = np.mean(deviations ** 4) / std ** 4 - 3.0
    return mean, std, skewness, kurtosis


def norm_hist(values, bins, vmax):
    """Histogram with `bins` equal-width bins over [0, vmax), normalised to sum 1.

    Example: vmax = 256, bins = 16 -> each bin is 16 values wide,
    value 37 goes to bin 37 * 16 // 256 = 2.
    """
    # Which bin each pixel falls into.
    bin_of_pixel = (values.astype(np.int64) * bins) // vmax
    bin_of_pixel = np.minimum(bin_of_pixel, bins - 1)    # safety: never past the last bin

    # Count the pixels in every bin.
    counts = np.bincount(bin_of_pixel.ravel(), minlength=bins).astype(np.float64)

    # Divide by the total so the bins sum to 1 (max(...,1) avoids dividing by 0).
    total = max(counts.sum(), 1.0)
    return counts / total


def color_features(rgb, rgb_bins=None, hue_bins=None):
    """rgb: (H, W, 3) uint8 image -> 1-D float32 colour feature vector."""
    settings = config.load("feature")
    if not rgb_bins:
        rgb_bins = settings["RGB_HIST_BINS"]
    if not hue_bins:
        hue_bins = settings["HUE_HIST_BINS"]

    hsv = to_hsv(rgb)

    # The 6 channels in the order R, G, B, H, S, V.
    channels = [rgb[..., 0], rgb[..., 1], rgb[..., 2],
                hsv[..., 0], hsv[..., 1], hsv[..., 2]]

    # Part 1: 4 statistics per channel -> 24 numbers.
    statistics = []
    for channel in channels:
        pixel_values = channel.astype(np.float64).ravel()
        mean, std, skewness, kurtosis = moments(pixel_values)
        statistics.extend([mean, std, skewness, kurtosis])

    # Part 2: one histogram for each of R, G, B (values 0..255).
    rgb_histograms = []
    for channel_number in range(3):
        rgb_histograms.append(norm_hist(rgb[..., channel_number], rgb_bins, 256))

    # Part 3: hue histogram. In OpenCV the hue goes from 0 to 179 (not 0..359).
    hue_histogram = norm_hist(hsv[..., 0], hue_bins, 180)

    feature_vector = np.concatenate([np.array(statistics)] + rgb_histograms + [hue_histogram])
    return feature_vector.astype(np.float32)


def color_names(rgb_bins=None, hue_bins=None):
    """Name and short explanation of every number in the colour vector (same order)."""
    settings = config.load("feature")
    if not rgb_bins:
        rgb_bins = settings["RGB_HIST_BINS"]
    if not hue_bins:
        hue_bins = settings["HUE_HIST_BINS"]

    names = []
    how = []

    # The 24 statistics.
    for channel in CHANNELS:
        for stat in STATS:
            names.append(f"color_{channel}_{stat}")
            how.append(f"{stat} of channel {channel} over all pixels")

    # The RGB histogram bins.
    for channel in "RGB":
        bin_width = 256 / rgb_bins
        for b in range(rgb_bins):
            names.append(f"color_hist_{channel}_bin{b:02d}")
            how.append(f"fraction of pixels with {channel} in [{b*bin_width:.0f},{(b+1)*bin_width:.0f})")

    # The hue histogram bins (described in degrees 0..360).
    bin_width = 360 / hue_bins
    for b in range(hue_bins):
        names.append(f"color_hue_bin{b:02d}")
        how.append(f"fraction of pixels with hue in [{b*bin_width:.0f},{(b+1)*bin_width:.0f}) degrees")

    return names, how
