"""run_enhancement_study.py - Enhancement comparison + kernel-size study (CSE281).

Dataset: Car License Plate Detection (Kaggle) - folders `images/` and `annotations/`
(PASCAL-VOC xml, one <bndbox> per plate).

Usage
-----
  python experiments/run_enhancement_study.py --images data/images \
         --annotations data/annotations --author "YourName"

DISCIPLINE: only the DEVELOPMENT split (70 %) is used here. The test split is never
read by this script (it only prints how many images were held back).

Experiments (one factor changed at a time, everything else fixed)
  E1  point operations / histogram methods  -> proxy IoU + contrast statistics
  E2  smoothing method x kernel size (3,5,7) under Gaussian and salt&pepper noise
      -> MSE / PSNR against the clean image
  E3  smoothing kernel size before detection (clean images)       -> proxy IoU
  E4  sharpening method                                           -> proxy IoU

Every run is appended to experiments/experiment_log.csv.

`proxy_detect` is a small stand-in detector (Sobel-X -> Otsu -> wide closing ->
area/aspect filter) so the enhancement stage can be scored by the project metric
(IoU). When segmentation.py / morphology.py are ready, replace it with
`pipeline.run_pipeline_a` - nothing else in this file changes.
"""
import argparse
import csv
import datetime as dt
import os
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import enhancement as E  # noqa: E402

LOG_FIELDS = ["run_id", "date", "author", "pipeline", "stage", "method", "parameters",
              "seed", "time_s", "metric", "value", "n_images", "split"]
MAX_SIDE = 640            # resize so the whole study stays fast on free Colab


# --------------------------------------------------------------------------- #
# data (fallback versions - use data.py of the Data Engineer when it exists)
# --------------------------------------------------------------------------- #
def load_gray(path, max_side=MAX_SIDE):
    """Read an image, convert BGR->gray, uint8, resize so max side <= max_side.

    Returns (gray, scale) where scale is the resize factor (to rescale the GT box).
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = min(1.0, max_side / max(gray.shape))
    if s < 1.0:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return gray, s


def read_boxes(ann_path, scale):
    """Return list of (x1,y1,x2,y2) scaled by `scale`.

    Supports PASCAL-VOC .xml (Kaggle original) and Supervisely .json
    (Dataset Ninja download).
    """
    boxes = []
    if ann_path.lower().endswith(".json"):
        import json
        with open(ann_path) as f:
            ann = json.load(f)
        for obj in ann.get("objects", []):
            (x1, y1), (x2, y2) = obj["points"]["exterior"]
            boxes.append(tuple(v * scale for v in (min(x1, x2), min(y1, y2),
                                                   max(x1, x2), max(y1, y2))))
        return boxes
    for obj in ET.parse(ann_path).getroot().iter("object"):
        b = obj.find("bndbox")
        v = [float(b.find(t).text) * scale for t in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append(tuple(v))
    return boxes


def find_annotation(ann_dir, image_file):
    """Annotation path for an image file, or None. Tries Cars1.xml, Cars1.png.json."""
    stem = os.path.splitext(image_file)[0]
    for cand in (stem + ".xml", image_file + ".json", stem + ".json"):
        path = os.path.join(ann_dir, cand)
        if os.path.exists(path):
            return path
    return None


def split_dev_test(names, seed=42, dev_frac=0.7):
    """Deterministic 70/30 split by file name. Returns (dev, test)."""
    names = sorted(names)
    idx = np.random.default_rng(seed).permutation(len(names))
    cut = int(round(dev_frac * len(names)))
    return [names[i] for i in idx[:cut]], [names[i] for i in idx[cut:]]


# --------------------------------------------------------------------------- #
# metrics (same formulas as metrics.py)
# --------------------------------------------------------------------------- #
def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a, b):
    m = mse(a, b)
    return 99.0 if m == 0 else float(10 * np.log10(255.0 ** 2 / m))


def box_iou(a, b):
    """IoU of two boxes (x1,y1,x2,y2). Empty/None box -> 0."""
    if a is None or b is None:
        return 0.0
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def best_iou(pred, gts):
    return max((box_iou(pred, g) for g in gts), default=0.0)


# --------------------------------------------------------------------------- #
# proxy detector
# --------------------------------------------------------------------------- #
def proxy_detect(gray):
    """Stand-in detector. Input uint8 gray (already enhanced) -> box or None."""
    sm = E.gaussian_filter(gray, 5)                       # fixed pre-smoothing
    gx = np.abs(E.sobel_gradients(sm)[0])
    gx8 = E.to_uint8(255.0 * gx / (gx.max() + 1e-9))
    _, bw = cv2.threshold(gx8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5)))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    h, w = gray.shape
    best, best_area = None, 0
    for i in range(1, n):
        x, y, bw_, bh, area = st[i]
        ar = bw_ / max(bh, 1)
        if area >= 0.002 * h * w and 2.0 <= ar <= 6.5 and area > best_area:
            best, best_area = (x, y, x + bw_, y + bh), area
    return best


# --------------------------------------------------------------------------- #
# noise (fixed seed). restoration.py of teammate 4 owns the real noise models.
# --------------------------------------------------------------------------- #
def add_noise(gray, kind, level, seed):
    rng = np.random.default_rng(seed)
    if kind == "gaussian":                                # level = sigma
        return E.to_uint8(gray.astype(np.float64) + rng.normal(0, level, gray.shape))
    out = gray.copy()                                     # salt & pepper, level = prob
    r = rng.random(gray.shape)
    out[r < level / 2] = 0
    out[r > 1 - level / 2] = 255
    return out


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
class Logger:
    def __init__(self, path, author, seed, n, split="dev"):
        self.path, self.author, self.seed, self.n, self.split = path, author, seed, n, split
        self.counter = 0
        self.new = not os.path.exists(path)
        self.prefix = dt.datetime.now().strftime("%m%d%H%M")

    def log(self, pipeline, stage, method, params, t, metric, value):
        self.counter += 1
        row = dict(run_id=f"ENH-{self.prefix}-{self.counter:03d}",
                   date=dt.date.today().isoformat(), author=self.author,
                   pipeline=pipeline, stage=stage, method=method, parameters=params,
                   seed=self.seed, time_s=f"{t:.4f}", metric=metric,
                   value=f"{value:.4f}", n_images=self.n, split=self.split)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, LOG_FIELDS)
            if self.new:
                w.writeheader()
                self.new = False
            w.writerow(row)
        return row


# --------------------------------------------------------------------------- #
# experiments
# --------------------------------------------------------------------------- #
def e1_point_ops(data, lg, figdir):
    print("\nE1  point operations / histogram methods (proxy IoU, higher=better)")
    print(f"{'method':16s} {'IoU':>6s} {'std':>7s} {'entropy':>8s} {'range':>6s}")
    res = {}
    for name, fn in E.POINT_METHODS.items():
        t0 = time.perf_counter()
        ious, stats = [], []
        for gray, gts in data:
            enh = fn(gray)
            ious.append(best_iou(proxy_detect(enh), gts))
            stats.append(E.image_stats(enh))
        dt_ = (time.perf_counter() - t0) / len(data)
        iou = float(np.mean(ious))
        sd = float(np.mean([s["std"] for s in stats]))
        en = float(np.mean([s["entropy"] for s in stats]))
        rg = float(np.mean([s["dyn_range"] for s in stats]))
        res[name] = iou
        print(f"{name:16s} {iou:6.3f} {sd:7.2f} {en:8.3f} {rg:6.1f}")
        lg.log("A", "point_ops", name, "-", dt_, "mean_IoU(proxy)", iou)
        lg.log("A", "point_ops", name, "-", dt_, "mean_std", sd)
        lg.log("A", "point_ops", name, "-", dt_, "mean_entropy", en)

    # figure: histograms before / after on the lowest-contrast dev image
    gray = min((g for g, _ in data), key=lambda g: g.std())
    show = ["none", "gamma_0.5", "stretch_1_99", "hist_eq", "clahe"]
    fig, ax = plt.subplots(2, len(show), figsize=(3.2 * len(show), 5.6))
    for j, name in enumerate(show):
        enh = E.POINT_METHODS[name](gray)
        ax[0, j].imshow(enh, cmap="gray", vmin=0, vmax=255)
        ax[0, j].set_title(name)
        ax[0, j].axis("off")
        ax[1, j].bar(range(256), E.histogram(enh), width=1.0, color="steelblue")
        ax[1, j].set_xlim(0, 255)
        ax[1, j].set_xlabel("gray level")
    ax[1, 0].set_ylabel("pixels")
    fig.suptitle("Fig. E1 - lowest-contrast dev image: before (none) and after")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_E1_point_ops_hist.png"), dpi=130)
    plt.close(fig)
    return res


def e2_smoothing_noise(data, lg, seed, figdir):
    print("\nE2  smoothing method x kernel size under noise (PSNR dB, higher=better)")
    noises = [("gaussian", 20), ("salt_pepper", 0.05)]
    ks = [3, 5, 7]
    table = {}
    for kind, level in noises:
        noisy = [add_noise(g, "gaussian" if kind == "gaussian" else "sp", level, seed + i)
                 for i, (g, _) in enumerate(data)]
        base = float(np.mean([psnr(g, n) for (g, _), n in zip(data, noisy)]))
        table[(kind, "no_filter", 0)] = base
        lg.log("A", "smoothing", "no_filter", f"noise={kind}:{level}", 0, "PSNR_dB", base)
        print(f"  noise={kind}({level})  no filter: {base:6.2f} dB")
        for name, fn in E.SMOOTH_METHODS.items():
            for k in ks:
                t0 = time.perf_counter()
                vals = [psnr(g, fn(n, k)) for (g, _), n in zip(data, noisy)]
                dt_ = (time.perf_counter() - t0) / len(data)
                p = float(np.mean(vals))
                table[(kind, name, k)] = p
                lg.log("A", "smoothing", name, f"k={k};noise={kind}:{level}", dt_,
                       "PSNR_dB", p)
                print(f"    {name:9s} k={k}: {p:6.2f} dB")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, (kind, level) in zip(ax, noises):
        for name in E.SMOOTH_METHODS:
            a.plot(ks, [table[(kind, name, k)] for k in ks], marker="o", label=name)
        a.axhline(table[(kind, "no_filter", 0)], color="k", ls="--", label="no filter")
        a.set_title(f"{kind} noise ({level})")
        a.set_xlabel("kernel size k")
        a.set_ylabel("PSNR (dB)")
        a.set_xticks(ks)
        a.legend()
    fig.suptitle("Fig. E2 - smoothing filters vs kernel size (dev set)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_E2_smoothing_psnr.png"), dpi=130)
    plt.close(fig)


def e3_kernel_vs_iou(data, lg):
    print("\nE3  Gaussian kernel size before detection (clean images, proxy IoU)")
    for k in (3, 5, 7):
        t0 = time.perf_counter()
        ious = [best_iou(proxy_detect(E.gaussian_filter(g, k)), gts) for g, gts in data]
        dt_ = (time.perf_counter() - t0) / len(data)
        v = float(np.mean(ious))
        print(f"  gaussian k={k}: IoU={v:.3f}")
        lg.log("A", "smoothing", "gaussian", f"k={k}", dt_, "mean_IoU(proxy)", v)


def e4_sharpening(data, lg):
    print("\nE4  sharpening method (proxy IoU)")
    for name, fn in E.SHARPEN_METHODS.items():
        t0 = time.perf_counter()
        ious = [best_iou(proxy_detect(fn(g)), gts) for g, gts in data]
        dt_ = (time.perf_counter() - t0) / len(data)
        v = float(np.mean(ious))
        print(f"  {name:10s}: IoU={v:.3f}")
        lg.log("A", "sharpening", name, "-", dt_, "mean_IoU(proxy)", v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--author", default="enhancement_engineer")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-images", type=int, default=0, help="0 = whole dev set")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    files = sorted(f for f in os.listdir(a.images)
                   if f.lower().endswith((".png", ".jpg", ".jpeg")))
    files = [f for f in files if find_annotation(a.annotations, f)]
    dev, test = split_dev_test(files, a.seed)
    print(f"{len(files)} images -> dev={len(dev)}  test={len(test)} (test NOT touched)")
    if a.max_images:
        dev = dev[:a.max_images]

    data = []
    for f in dev:
        gray, sc = load_gray(os.path.join(a.images, f))
        data.append((gray, read_boxes(find_annotation(a.annotations, f), sc)))

    lg = Logger(os.path.join(a.out, "experiment_log.csv"), a.author, a.seed, len(data))
    e1_point_ops(data, lg, figdir)
    e2_smoothing_noise(data, lg, a.seed, figdir)
    e3_kernel_vs_iou(data, lg)
    e4_sharpening(data, lg)
    print(f"\nlog -> {lg.path}\nfigures -> {figdir}")


if __name__ == "__main__":
    main()
