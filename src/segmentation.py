"""Segmentation stage: edge/point/line detection, thresholding and Hough edge linking.

All public functions take a 2-D uint8 grayscale image unless stated otherwise.
From-scratch operations (plain loops, NumPy only for array storage): `sobel_numpy` and `otsu_numpy`.

Run the detector and threshold studies (DEV split only) from the repository root:
    python src/segmentation.py --img-dir data/raw/ds/img --ann-dir data/raw/ds/ann
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np

ROBERTS_X = np.array([[1, 0], [0, -1]], np.float64)
ROBERTS_Y = np.array([[0, 1], [-1, 0]], np.float64)
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float64)
PREWITT_Y = PREWITT_X.T
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float64)
SOBEL_Y = SOBEL_X.T
LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float64)
LAPLACIAN_8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float64)
LINE_KERNELS = {
    "horizontal": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], np.float64),
    "vertical": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], np.float64),
    "+45": np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], np.float64),
    "-45": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], np.float64),
}


def _filter(image, kernel):
    anchor = (0, 0) if kernel.shape == (2, 2) else (-1, -1)
    return cv2.filter2D(image, cv2.CV_64F, kernel, anchor=anchor)


def _to_uint8(response):
    """Scale an absolute filter response to the range 0..255."""
    mag = np.abs(response)
    peak = mag.max()
    if peak == 0:
        return np.zeros(mag.shape, np.uint8)
    return np.round(mag * 255.0 / peak).astype(np.uint8)


# ---------------- edge detectors ----------------
def roberts(image):
    return _to_uint8(np.hypot(_filter(image, ROBERTS_X), _filter(image, ROBERTS_Y)))


def prewitt(image):
    return _to_uint8(np.hypot(_filter(image, PREWITT_X), _filter(image, PREWITT_Y)))


def sobel(image):
    return _to_uint8(np.hypot(_filter(image, SOBEL_X), _filter(image, SOBEL_Y)))


def sobel_vertical(image):
    """|Gx| only: responds to vertical edges, which are dense in plate characters."""
    return _to_uint8(_filter(image, SOBEL_X))


def sobel_numpy(image):
    """Sobel magnitude from scratch: own border mirroring, convolution, square root and scaling."""
    h, w = image.shape
    img = image.tolist()
    mag = [[0.0] * w for _ in range(h)]
    peak = 0.0
    for y in range(h):
        # mirror the border without repeating the edge pixel
        up = img[y - 1] if y > 0 else img[1]
        mid = img[y]
        down = img[y + 1] if y < h - 1 else img[h - 2]
        for x in range(w):
            l = x - 1 if x > 0 else 1
            r = x + 1 if x < w - 1 else w - 2
            gx = (up[r] + 2 * mid[r] + down[r]) - (up[l] + 2 * mid[l] + down[l])
            gy = (down[l] + 2 * down[x] + down[r]) - (up[l] + 2 * up[x] + up[r])
            value = (gx * gx + gy * gy) ** 0.5
            mag[y][x] = value
            if value > peak:
                peak = value
    out = np.zeros((h, w), np.uint8)
    if peak > 0:
        for y in range(h):
            for x in range(w):
                out[y, x] = round(mag[y][x] * 255.0 / peak)
    return out


def laplacian(image, eight_connected=False):
    return _to_uint8(_filter(image, LAPLACIAN_8 if eight_connected else LAPLACIAN_4))


def log_edges(image, sigma=1.0):
    """Magnitude of the Laplacian of Gaussian response."""
    return _to_uint8(_filter(cv2.GaussianBlur(image, (0, 0), sigma), LAPLACIAN_4))


EDGE_DETECTORS = {
    "roberts": roberts,
    "prewitt": prewitt,
    "sobel": sobel,
    "sobel_gx": sobel_vertical,
    "laplacian": laplacian,
    "log": log_edges,
}


# ---------------- point and line detection ----------------
def detect_points(image, ratio=0.9):
    """Isolated points: |Laplacian-8 response| >= ratio * its maximum."""
    response = np.abs(_filter(image, LAPLACIAN_8))
    if response.max() == 0:
        return np.zeros(image.shape, np.uint8)
    return np.where(response >= ratio * response.max(), 255, 0).astype(np.uint8)


def detect_lines(image, direction="horizontal", ratio=0.5):
    """One-pixel-wide bright lines in one of four directions."""
    response = np.maximum(_filter(image, LINE_KERNELS[direction]), 0)
    if response.max() == 0:
        return np.zeros(image.shape, np.uint8)
    return np.where(response >= ratio * response.max(), 255, 0).astype(np.uint8)


# ---------------- thresholding ----------------
def threshold_global(image, t=127):
    return np.where(image > t, 255, 0).astype(np.uint8)


def otsu_numpy(image):
    """Otsu from scratch: own histogram, class statistics, search and binarisation."""
    h, w = image.shape
    img = image.tolist()
    hist = [0] * 256
    for row in img:
        for v in row:
            hist[v] += 1
    total = h * w
    total_sum = 0
    for i in range(256):
        total_sum += i * hist[i]
    best_t, best_var = 0, 0.0
    n0, sum0 = 0, 0
    for t in range(256):
        n0 += hist[t]
        sum0 += t * hist[t]
        n1 = total - n0
        if n0 == 0 or n1 == 0:
            continue
        diff = sum0 / n0 - (total_sum - sum0) / n1
        var = (n0 / total) * (n1 / total) * diff * diff
        if var > best_var:
            best_t, best_var = t, var
    out = np.zeros((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            if img[y][x] > best_t:
                out[y, x] = 255
    return best_t, out


def threshold_otsu(image):
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def threshold_adaptive(image, block_size=31, c=-10, stat="mean"):
    """Local threshold T = local mean - C. A negative C keeps only clearly brighter pixels."""
    flag = cv2.ADAPTIVE_THRESH_MEAN_C if stat == "mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    return cv2.adaptiveThreshold(image, 255, flag, cv2.THRESH_BINARY, block_size, c)


# ---------------- edge linking ----------------
def hough_link(binary, threshold=40, min_length=30, max_gap=5):
    """Link edge pixels into straight segments with the probabilistic Hough transform.

    Returns (mask with the segments drawn, list of (x1, y1, x2, y2)).
    """
    cv2.setRNGSeed(42)
    found = cv2.HoughLinesP(binary, 1, np.pi / 180, threshold,
                            minLineLength=min_length, maxLineGap=max_gap)
    mask = np.zeros_like(binary)
    lines = [] if found is None else [tuple(int(v) for v in ln) for ln in found.reshape(-1, 4)]
    for x1, y1, x2, y2 in lines:
        cv2.line(mask, (x1, y1), (x2, y2), 255, 2)
    return mask, lines


def segment(image, detector="sobel_gx", method="otsu", **kwargs):
    """Entry point for pipeline.py: grayscale image -> binary edge mask."""
    edges = EDGE_DETECTORS[detector](image)
    methods = {"global": threshold_global, "otsu": threshold_otsu, "adaptive": threshold_adaptive}
    return methods[method](edges, **kwargs)


# ================ studies (run this file directly) ================
def probe_box(mask):
    """Fixed probe used ONLY to compare segmentation outputs (not the final morphology stage):
    17x5 closing, 3x3 opening, then the largest component with aspect ratio 2..6."""
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = [(x, y, w, h) for x, y, w, h in boxes if 2 <= w / h <= 6 and w * h >= 600]
    if not boxes:
        return (0, 0, 0, 0)
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    return (x, y, x + w, y + h)


def best_iou(box, truths):
    return max((compute_iou(box, t) for t in truths), default=0.0)


def experiments():
    """(study, name, parameters, function gray -> binary mask)."""
    out = []
    for name in EDGE_DETECTORS:
        out.append(("detector", name, "threshold=otsu",
                    lambda g, n=name: segment(g, n, "otsu")))
    for t in (50, 100, 127):
        out.append(("threshold", f"global_{t}", "detector=sobel_gx",
                    lambda g, t=t: segment(g, "sobel_gx", "global", t=t)))
    out.append(("threshold", "otsu", "detector=sobel_gx",
                lambda g: segment(g, "sobel_gx", "otsu")))
    for method in ("mean", "gaussian"):
        for block, c in ((15, -10), (31, -10), (31, -30)):
            out.append(("threshold", f"adaptive_{method}_b{block}_c{c}", "detector=sobel_gx",
                        lambda g, m=method, b=block, c=c: segment(
                            g, "sobel_gx", "adaptive", block_size=b, c=c, stat=m)))
    out.append(("linking", "sobel_gx_otsu_hough", "thr=40 len=15 gap=5",
                lambda g: hough_link(segment(g), 40, 15, 5)[0]))
    for sigma in (10, 25):
        for name in ("roberts", "sobel_gx", "log"):
            out.append(("noise", f"{name}_gauss{sigma}", f"sigma={sigma} seed=42 otsu",
                        lambda g, n=name, s=sigma: segment(add_noise(g, "gaussian", s, 42), n)))
    return out


def evaluate(images, truths, fn):
    raw, probe, elapsed = [], [], 0.0
    for gray, gt in zip(images, truths):
        start = time.perf_counter()
        mask = fn(gray)
        elapsed += time.perf_counter() - start
        raw.append(best_iou(_largest_contour_box(mask), gt))
        probe.append(best_iou(probe_box(mask), gt))
    return {"mean_iou_largest": round(float(np.mean(raw)), 4),
            "mean_iou_probe": round(float(np.mean(probe)), 4),
            "acc50_probe": round(float(np.mean(np.array(probe) >= 0.5)), 4),
            "ms_per_image": round(1000 * elapsed / len(images), 2)}


def save_figure(path, panels, cols=4):
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.9 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    # imported here so that `import segmentation` stays light and pipeline.py can import it safely
    global plt, add_noise, load_ground_truth, load_image, split_dataset
    global compute_iou, compute_mse, _largest_contour_box, simple_baseline, trivial_baseline
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data import add_noise, load_ground_truth, load_image, split_dataset
    from metrics import compute_iou, compute_mse
    from pipeline import _largest_contour_box, simple_baseline, trivial_baseline

    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default="data/raw/ds/img")
    ap.add_argument("--ann-dir", default="data/raw/ds/ann")
    ap.add_argument("--out", default="experiments")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)

    dev, _ = split_dataset(args.img_dir)          # the test split is never read
    images, truths = [], []
    for f in dev:
        gray, size = load_image(os.path.join(args.img_dir, f), grayscale=True)
        images.append(gray)
        truths.append(load_ground_truth(os.path.join(args.ann_dir, f + ".json"), size))

    runs = [("baseline", "trivial_127", "-", lambda g: trivial_baseline(g)[1]),
            ("baseline", "simple_otsu_open", "-", lambda g: simple_baseline(g)[1])]
    rows = []
    for study, name, params, fn in runs + experiments():
        row = {"stage": "segmentation", "study": study, "method": name, "params": params,
               "split": "dev", "n_images": len(images), **evaluate(images, truths, fn)}
        rows.append(row)
        print(row["study"], name, row["mean_iou_largest"], row["mean_iou_probe"], row["acc50_probe"])
    with open(os.path.join(args.out, "segmentation_experiments.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # From-scratch vs OpenCV on every dev image
    sob, ots_t, ots_px = [], [], []
    sob_px = []
    for g in images:
        gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ref = np.round(mag * 255.0 / mag.max()).astype(np.uint8)
        mine = sobel_numpy(g)
        sob.append(compute_mse(mine, ref))
        sob_px.append(np.mean(mine != ref))
        t_cv, b_cv = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t_np, b_np = otsu_numpy(g)
        ots_t.append(abs(t_np - t_cv))
        ots_px.append(np.mean(b_np != b_cv))
    lines = [f"Sobel from scratch vs cv2.Sobel: max MSE = {max(sob):.6f}",
             f"Sobel from scratch vs cv2.Sobel: max differing pixel fraction = {max(sob_px):.6f}",
             f"Otsu from scratch vs cv2: max |threshold difference| = {max(ots_t):.0f}",
             f"Otsu from scratch vs cv2: max differing pixel fraction = {max(ots_px):.6f}"]
    with open(os.path.join(args.out, "segmentation_numpy_vs_opencv.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Figures on the dev image where sobel_gx + Otsu + probe does best
    scores = [best_iou(probe_box(segment(g)), t) for g, t in zip(images, truths)]
    i = int(np.argmax(scores))
    g = images[i]
    fig_dir = os.path.join(args.out, "figures")
    save_figure(os.path.join(fig_dir, "seg_edge_detectors.png"),
                [("input", g)] + [(n, fn(g)) for n, fn in EDGE_DETECTORS.items()])
    e = sobel_vertical(g)
    save_figure(os.path.join(fig_dir, "seg_thresholds.png"),
                [("sobel |Gx|", e), ("global 127", threshold_global(e)),
                 ("otsu", threshold_otsu(e)), ("adaptive mean", threshold_adaptive(e))])
    save_figure(os.path.join(fig_dir, "seg_points_lines_hough.png"),
                [("points", detect_points(g))]
                + [(f"lines {d}", detect_lines(g, d)) for d in LINE_KERNELS]
                + [("Hough linking", hough_link(segment(g), 40, 15, 5)[0])], cols=3)


if __name__ == "__main__":
    main()
