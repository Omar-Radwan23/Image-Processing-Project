"""DFT and frequency-domain filtering (role 4). Grayscale uint8 images."""
import numpy as np


def dft2_naive(f):
    """2-D DFT from its definition, as two matrix products. Small images only."""
    M, N = f.shape
    u = np.arange(M)
    v = np.arange(N)
    Wm = np.exp(-2j * np.pi * np.outer(u, u) / M)
    Wn = np.exp(-2j * np.pi * np.outer(v, v) / N)
    return Wm @ f @ Wn


def magnitude_spectrum(img):
    """Centred log spectrum scaled to 0..255, for display."""
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    s = np.log1p(np.abs(F))
    return (255 * s / max(s.max(), 1e-12)).astype(np.uint8)


def distance_grid(shape):
    """D(u,v): distance of every frequency from the centre of a shifted spectrum."""
    P, Q = shape
    u = np.arange(P) - P // 2
    v = np.arange(Q) - Q // 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def make_filter(shape, kind="gaussian", cutoff=0.15, order=2, highpass=False):
    """Transfer function H. cutoff is D0 as a fraction of min(shape)."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    D = distance_grid(shape)
    D0 = cutoff * min(shape)
    if kind == "ideal":
        H = (D <= D0).astype(np.float64)
    elif kind == "butterworth":
        H = 1.0 / (1.0 + (D / D0) ** (2 * order))
    elif kind == "gaussian":
        H = np.exp(-(D ** 2) / (2 * D0 ** 2))
    else:
        raise ValueError(f"unknown filter kind: {kind}")
    return 1.0 - H if highpass else H


def frequency_filter(img, kind="gaussian", cutoff=0.15, order=2, highpass=False):
    """Pad -> FFT -> shift -> multiply by H -> inverse -> crop."""
    M, N = img.shape
    # pad to about double size to limit wrap-around error
    padded = np.pad(img.astype(np.float64), ((0, M), (0, N)), mode="symmetric")
    F = np.fft.fftshift(np.fft.fft2(padded))
    H = make_filter(padded.shape, kind, cutoff, order, highpass)
    g = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))[:M, :N]
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)
