"""verify_enhancement.py - checks NumPy implementations against OpenCV and
re-computes every hand-worked example. Run:  python tests/verify_enhancement.py

Exit code 0 only if every check passes.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import enhancement as E  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def make_test_image(seed=0, shape=(120, 160)):
    """Textured test image (smooth gradient + shapes + noise) - verification only."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    img = 60 + 0.4 * x + 0.2 * y + rng.normal(0, 12, shape)
    img[40:80, 50:120] += 70
    return np.clip(img, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Part A: NumPy vs OpenCV (different sizes, different seeds)
# --------------------------------------------------------------------------- #
print("=== A. NumPy vs OpenCV ===")
for seed in (0, 1, 2):
    img = make_test_image(seed)
    f32 = img.astype(np.float32)
    tag = f"(seed {seed})"

    check("equalize_hist == cv2.equalizeHist",
          np.array_equal(E.equalize_hist(img), cv2.equalizeHist(img)), tag)
    check("negative == cv2.bitwise_not",
          np.array_equal(E.negative(img), cv2.bitwise_not(img)), tag)

    for k in (3, 5, 7):
        cv_med = cv2.medianBlur(img, k)
        check(f"median_filter k={k} == cv2.medianBlur",
              np.array_equal(E.median_filter(img, k), cv_med), tag)

        cv_mean = cv2.blur(f32, (k, k), borderType=cv2.BORDER_REFLECT_101)
        d = np.abs(E.mean_filter(img, k, as_float=True) - cv_mean).max()
        check(f"mean_filter k={k} (float) max|diff|<1e-3", d < 1e-3, f"{tag} diff={d:.2e}")

        s = E.default_sigma(k)
        cv_g = cv2.GaussianBlur(f32, (k, k), sigmaX=s, sigmaY=s,
                                borderType=cv2.BORDER_REFLECT_101)
        d = np.abs(E.gaussian_filter(img, k, s, as_float=True) - cv_g).max()
        check(f"gaussian_filter k={k} (float) max|diff|<1e-3", d < 1e-3, f"{tag} diff={d:.2e}")

    cv_l = cv2.Laplacian(f32, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT_101)
    d = np.abs(E.laplacian(img) - cv_l).max()
    check("laplacian max|diff|<1e-3", d < 1e-3, f"{tag} diff={d:.2e}")

    gx, gy = E.sobel_gradients(img)
    cx = cv2.Sobel(f32, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    cy = cv2.Sobel(f32, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    d = max(np.abs(gx - cx).max(), np.abs(gy - cy).max())
    check("sobel gx,gy max|diff|<1e-3", d < 1e-3, f"{tag} diff={d:.2e}")

    cv_n = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    d = np.abs(E.contrast_stretch(img).astype(int) - cv_n.astype(int)).max()
    check("contrast_stretch vs cv2.normalize max|diff|<=1", d <= 1, f"{tag} diff={d}")

# --------------------------------------------------------------------------- #
# Part B: hand-worked examples (calculated on paper, see comments)
# --------------------------------------------------------------------------- #
print("\n=== B. Hand-worked examples ===")

# B1. Mean / median on a 3x3 patch that contains an outlier (250)
#     patch = [[10,20,30],[40,250,60],[70,80,90]]
#     mean  = (10+20+30+40+250+60+70+80+90)/9 = 650/9 = 72.22 -> 72
#     median: sorted = 10,20,30,40,60,70,80,90,250 -> 5th value = 60
patch = np.array([[10, 20, 30], [40, 250, 60], [70, 80, 90]], dtype=np.uint8)
m = E.mean_filter(patch, 3)[1, 1]
md = E.median_filter(patch, 3)[1, 1]
print(f"  mean centre   : code={m}  hand=72")
print(f"  median centre : code={md}  hand=60")
check("B1 mean centre = 72", m == 72)
check("B1 median centre = 60", md == 60)

# B2. Laplacian sharpening  patch = [[50,50,50],[50,60,50],[50,50,50]]
#     lap = 50+50+50+50 - 4*60 = -40 ;  g = f - lap = 60 + 40 = 100
patch2 = np.array([[50, 50, 50], [50, 60, 50], [50, 50, 50]], dtype=np.uint8)
lap = E.laplacian(patch2)[1, 1]
g = E.laplacian_sharpen(patch2)[1, 1]
print(f"  laplacian     : code={lap:.0f}  hand=-40")
print(f"  sharpened     : code={g}  hand=100")
check("B2 laplacian = -40", lap == -40)
check("B2 sharpened = 100", g == 100)

# B3. Sobel on a vertical step edge  [[0,0,100]]*3 -> centre gx = (100*1+100*2+100*1)=400
step = np.array([[0, 0, 100]] * 3, dtype=np.uint8)
gx, gy = E.sobel_gradients(step)
print(f"  sobel gx(centre): code={gx[1, 1]:.0f}  hand=400 ; gy={gy[1, 1]:.0f} hand=0")
check("B3 Sobel gx=400, gy=0", gx[1, 1] == 400 and gy[1, 1] == 0)

# B4. Point operations
#     negative r=200 -> 255-200 = 55
#     log  r=3 in image with max 255: c=255/ln(256)=45.99 ; s=45.99*ln(4)=63.76 -> 64
#     gamma r=64, gamma=0.5: s = 255*(64/255)^0.5 = 255*0.50098 = 127.75 -> 128
p = np.array([[3, 64, 200, 255]], dtype=np.uint8)
neg = E.negative(p)[0, 2]
lg = E.log_transform(p)[0, 0]
gm = E.gamma_transform(p, 0.5)[0, 1]
print(f"  negative(200) : code={neg}  hand=55")
print(f"  log(3)        : code={lg}  hand=64")
print(f"  gamma(64,0.5) : code={gm}  hand=128")
check("B4 negative=55", neg == 55)
check("B4 log=64", lg == 64)
check("B4 gamma=128", gm == 128)

# B5. Histogram equalization, 3-bit image (L=8), 4x4
#     img = [[1,1,2,2],[3,3,3,3],[4,4,5,5],[6,6,7,7]]
#     counts k=1..7 : 2,2,4,2,2,2,2   N=16
#     cdf          : 2,4,8,10,12,14,16  -> cdf_min = 2
#     s_k = round((cdf-2)/(16-2)*7) = (cdf-2)/2 -> 0,1,3,4,5,6,7
#     out = [[0,0,1,1],[3,3,3,3],[4,4,5,5],[6,6,7,7]]
img8 = np.array([[1, 1, 2, 2], [3, 3, 3, 3], [4, 4, 5, 5], [6, 6, 7, 7]], dtype=np.uint8)
hand = np.array([[0, 0, 1, 1], [3, 3, 3, 3], [4, 4, 5, 5], [6, 6, 7, 7]], dtype=np.uint8)
out = E.equalize_hist(img8, levels=8)
print("  equalized (L=8) code:\n", out, "\n  hand:\n", hand)
check("B5 equalization L=8", np.array_equal(out, hand))

# B6. Output-size formula (N - F + 2P)/S + 1 : N=5, F=3, P=1, S=1 -> 5 ; P=0 -> 3
N, F, S = 5, 3, 1
print(f"  output size P=1: {(N - F + 2 * 1) // S + 1}, P=0: {(N - F) // S + 1}")
check("B6 'same' output size", E.mean_filter(np.zeros((5, 5), np.uint8), 3).shape == (5, 5))

print()
if FAILS:
    print(f"{len(FAILS)} CHECK(S) FAILED:", FAILS)
    sys.exit(1)
print("ALL CHECKS PASSED")
