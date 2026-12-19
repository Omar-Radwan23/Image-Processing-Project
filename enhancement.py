"""enhancement.py - Work package 3 (Enhancement Engineer), CSE281.

Point operations, histogram processing, spatial smoothing and sharpening.
Every function here is written in NumPy first and is checked against the
OpenCV version in ``tests/verify_enhancement.py``.

Conventions (identical for the NumPy and the OpenCV versions)
-------------------------------------------------------------
* Input  : 2-D grayscale ``uint8`` array, values 0..255 (from ``data.load_image``).
* Output : ``uint8`` 0..255 unless the docstring says ``float64``.
* Border : mean / Gaussian / Laplacian / Sobel -> reflection without repeating the
           edge pixel (np.pad 'reflect' == cv2.BORDER_REFLECT_101, OpenCV's default).
           median -> replication (np.pad 'edge' == cv2.medianBlur's internal border).
* Kernels are applied as correlation (like cv2.filter2D). All kernels used here are
  symmetric or anti-symmetric, so convolution only changes the sign of Sobel.
"""
import numpy as np
import cv2
from numpy.lib.stride_tricks import sliding_window_view

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def to_uint8(x):
    """Round and clip a float array to uint8 0..255."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _pad(img, r, mode):
    """Pad an image by r pixels. mode: 'reflect' (BORDER_REFLECT_101) or 'edge'."""
    return np.pad(img, r, mode=mode)


# --------------------------------------------------------------------------- #
# 1. point operations   s = T(r)
# --------------------------------------------------------------------------- #


def negative(img, levels=256):
    """Image negative: s = (L-1) - r. Brings out bright detail in dark regions."""
    return ((levels - 1) - img.astype(np.int32)).astype(np.uint8)


def log_transform(img):
    """Log transform: s = c*log(1+r), c = 255/log(1+max(r)).

    Expands dark values and compresses bright ones (fixes under-exposure).
    """
    r = img.astype(np.float64)
    m = r.max()
    if m == 0:
        return img.copy()
    c = 255.0 / np.log(1.0 + m)
    return to_uint8(c * np.log(1.0 + r))


def gamma_transform(img, gamma, c=1.0):
    """Power-law: s = 255*c*(r/255)**gamma. gamma<1 brightens, gamma>1 darkens."""
    r = img.astype(np.float64) / 255.0
    return to_uint8(255.0 * c * np.power(r, gamma))


def contrast_stretch(img, low_pct=0.0, high_pct=100.0):
    """Linear contrast stretching between two percentiles.

    low_pct=0, high_pct=100 is plain min-max stretching. Using e.g. (1, 99) makes
    the stretch robust to a few very dark/bright outlier pixels.
    """
    r = img.astype(np.float64)
    lo, hi = np.percentile(r, [low_pct, high_pct])
    if hi <= lo:
        return img.copy()
    return to_uint8((r - lo) / (hi - lo) * 255.0)


# --------------------------------------------------------------------------- #
# 2. histogram processing
# --------------------------------------------------------------------------- #


def histogram(img, levels=256):
    """Histogram h(r_k) = number of pixels with gray level k."""
    return np.bincount(img.ravel(), minlength=levels)


def equalize_hist(img, levels=256):
    """Global histogram equalization.

    s_k = round( (cdf(k) - cdf_min) / (N - cdf_min) * (L-1) )
    (same formula as cv2.equalizeHist, so the result is bit-identical).
    """
    h = histogram(img, levels)
    cdf = np.cumsum(h)
    n = img.size
    cdf_min = cdf[np.nonzero(h)[0][0]]
    if n == cdf_min:                      # constant image
        return img.copy()
    lut = np.rint((cdf - cdf_min) / (n - cdf_min) * (levels - 1))
    lut = np.clip(lut, 0, levels - 1).astype(np.uint8)
    return lut[img]


def clahe(img, clip_limit=2.0, tile=(8, 8)):
    """CLAHE (OpenCV). Local equalization, limits noise amplification.

    Used as an extra method for uneven illumination (not required to be in NumPy).
    """
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile).apply(img)


# --------------------------------------------------------------------------- #
# 3. spatial filtering core
# --------------------------------------------------------------------------- #


def correlate2d(img, kernel, border="reflect"):
    """Spatial correlation, stride 1, 'same' output size.

    Output size = (N - F + 2P)/S + 1 with P = F//2, S = 1  ->  N (same as input).
    Returns float64 (no rounding) so callers decide how to quantise.
    """
    kh, kw = kernel.shape
    padded = _pad(img.astype(np.float64), kh // 2, border) if kh == kw else None
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("ijkl,kl->ij", windows, kernel.astype(np.float64))


# ---- smoothing ------------------------------------------------------------ #


def mean_filter(img, k=3, as_float=False):
    """Mean (box) filter, k x k. Removes Gaussian-like noise but blurs edges."""
    out = correlate2d(img, np.full((k, k), 1.0 / (k * k)), "reflect")
    return out if as_float else to_uint8(out)


def default_sigma(k):
    """Same default sigma OpenCV uses for a k x k Gaussian."""
    return 0.3 * ((k - 1) * 0.5 - 1) + 0.8


def gaussian_kernel(k, sigma=None):
    """Normalised k x k Gaussian kernel (sum = 1), separable outer product."""
    sigma = default_sigma(k) if sigma is None else sigma
    ax = np.arange(k) - (k - 1) / 2.0
    g = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)


def gaussian_filter(img, k=5, sigma=None, as_float=False):
    """Gaussian smoothing. Weights the centre more than the mean filter does."""
    out = correlate2d(img, gaussian_kernel(k, sigma), "reflect")
    return out if as_float else to_uint8(out)


def median_filter(img, k=3):
    """Median filter, k x k, replicate border. Best against salt-and-pepper noise."""
    padded = _pad(img, k // 2, "edge")
    win = sliding_window_view(padded, (k, k)).reshape(img.shape[0], img.shape[1], -1)
    return np.median(win, axis=-1).astype(np.uint8)


# ---- sharpening / derivatives -------------------------------------------- #

LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T.copy()


def laplacian(img):
    """Laplacian (4-neighbour, centre -4). Returns float64, signed."""
    return correlate2d(img, LAPLACIAN_4, "reflect")


def laplacian_sharpen(img, c=1.0):
    """g = f - c*Laplacian(f)  (minus because the centre coefficient is negative)."""
    return to_uint8(img.astype(np.float64) - c * laplacian(img))


def unsharp_mask(img, k=5, sigma=None, amount=1.0):
    """Unsharp masking / high-boost: g = f + amount*(f - blur(f)).

    amount=1 is classic unsharp masking, amount>1 is high-boost filtering.
    """
    f = img.astype(np.float64)
    blur = gaussian_filter(img, k, sigma, as_float=True)
    return to_uint8(f + amount * (f - blur))


def sobel_gradients(img):
    """Return (gx, gy) as float64."""
    return correlate2d(img, SOBEL_X, "reflect"), correlate2d(img, SOBEL_Y, "reflect")


def sobel_magnitude(img):
    """Gradient magnitude sqrt(gx^2 + gy^2), float64."""
    gx, gy = sobel_gradients(img)
    return np.hypot(gx, gy)


def gradient_sharpen(img, c=0.25):
    """Gradient sharpening: g = f + c*|grad f|. Boosts edges, also boosts noise."""
    return to_uint8(img.astype(np.float64) + c * sobel_magnitude(img))


# --------------------------------------------------------------------------- #
# 4. measures used by the experiments
# --------------------------------------------------------------------------- #


def image_stats(img):
    """Return dict(mean, std, entropy, dyn_range) - simple histogram descriptors.

    std     ~ global contrast, entropy ~ information content of the histogram,
    dyn_range = max - min (how much of 0..255 is used).
    """
    h = histogram(img).astype(np.float64)
    p = h / h.sum()
    p = p[p > 0]
    return {
        "mean": float(img.mean()),
        "std": float(img.std()),
        "entropy": float(-(p * np.log2(p)).sum()),
        "dyn_range": int(img.max()) - int(img.min()),
    }


# --------------------------------------------------------------------------- #
# 5. registry used by the experiment scripts and the pipelines
# --------------------------------------------------------------------------- #

POINT_METHODS = {
    "none": lambda im: im.copy(),
    "negative": negative,
    "log": log_transform,
    "gamma_0.5": lambda im: gamma_transform(im, 0.5),
    "gamma_0.7": lambda im: gamma_transform(im, 0.7),
    "gamma_1.5": lambda im: gamma_transform(im, 1.5),
    "stretch_minmax": lambda im: contrast_stretch(im, 0, 100),
    "stretch_1_99": lambda im: contrast_stretch(im, 1, 99),
    "hist_eq": equalize_hist,
    "clahe": clahe,
}

SMOOTH_METHODS = {
    "mean": mean_filter,
    "gaussian": gaussian_filter,
    "median": median_filter,
}

SHARPEN_METHODS = {
    "none": lambda im: im.copy(),
    "laplacian": laplacian_sharpen,
    "unsharp": unsharp_mask,
    "gradient": gradient_sharpen,
}
