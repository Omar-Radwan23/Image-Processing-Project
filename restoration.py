"""Noise models, spatial restoration filters and PSNR (role 4). Grayscale uint8 images."""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ---------- Noise models ----------
def add_gaussian_noise(img, sigma=20, mean=0, seed=0):
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(mean, sigma, img.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount=0.05, salt_ratio=0.5, seed=0):
    """amount: fraction of corrupted pixels. salt_ratio=1 -> salt only, 0 -> pepper only."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    corrupted = rng.random(img.shape) < amount
    salt = rng.random(img.shape) < salt_ratio
    out[corrupted & salt] = 255
    out[corrupted & ~salt] = 0
    return out


# ---------- Metrics ----------
def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a, b):
    error = mse(a, b)
    return float("inf") if error == 0 else float(10 * np.log10(255.0 ** 2 / error))


# ---------- Spatial filters (from scratch, NumPy) ----------
def _windows(img, k, border):
    """All k x k neighbourhoods, shape (H, W, k, k)."""
    if k < 3 or k % 2 == 0:
        raise ValueError("k must be an odd number >= 3")
    padded = np.pad(img, k // 2, mode=border)
    return sliding_window_view(padded, (k, k))


def _to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def mean_filter(img, k=3):
    # 'reflect' matches the default border of cv2.blur
    return _to_uint8(_windows(img, k, "reflect").mean(axis=(2, 3)))


def median_filter(img, k=3):
    # 'edge' (replicate) matches the border of cv2.medianBlur
    return _to_uint8(np.median(_windows(img, k, "edge"), axis=(2, 3)))


def max_filter(img, k=3):
    return _windows(img, k, "reflect").max(axis=(2, 3))


def min_filter(img, k=3):
    return _windows(img, k, "reflect").min(axis=(2, 3))


def midpoint_filter(img, k=3):
    w = _windows(img, k, "reflect")
    return _to_uint8((w.max(axis=(2, 3)).astype(np.float64) + w.min(axis=(2, 3))) / 2)


def alpha_trimmed_filter(img, k=3, d=2):
    """Sort each window, drop d/2 lowest and d/2 highest values, average the rest."""
    if d < 0 or d % 2 or d >= k * k:
        raise ValueError("d must be even and 0 <= d < k*k")
    w = _windows(img, k, "reflect")
    flat = np.sort(w.reshape(*img.shape, k * k), axis=-1)
    return _to_uint8(flat[..., d // 2: k * k - d // 2].mean(axis=-1))


def gaussian_filter(img, k=3, sigma=0):
    """OpenCV Gaussian smoothing, used as a comparison method."""
    return cv2.GaussianBlur(img, (k, k), sigma)


SPATIAL_FILTERS = {
    "mean": mean_filter,
    "gaussian": gaussian_filter,
    "median": median_filter,
    "max": max_filter,
    "min": min_filter,
    "midpoint": midpoint_filter,
    "alpha_trimmed": alpha_trimmed_filter,
}


def compare_with_opencv(img, k=3):
    """Max and mean absolute pixel difference between our filters and OpenCV."""
    pairs = {
        "mean": (mean_filter(img, k), cv2.blur(img, (k, k))),
        "median": (median_filter(img, k), cv2.medianBlur(img, k)),
    }
    result = {}
    for name, (ours, theirs) in pairs.items():
        diff = np.abs(ours.astype(int) - theirs.astype(int))
        result[name] = {"max_diff": int(diff.max()), "mean_diff": float(diff.mean())}
    return result
