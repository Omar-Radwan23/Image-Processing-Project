# Enhancement results - real dev set (303 images, seed 42, test set untouched)

Dataset: Car License Plate (Kaggle / Dataset Ninja), 433 images, 471 boxes, split 303 dev / 130 test.
Reproduce: `python experiments/run_enhancement_study.py --images <ds>/img --annotations <ds>/ann`
Source of every number: `experiments/experiment_log.csv` (57 runs) and `study_output_dev.txt`.

## E2 - smoothing x kernel size (PSNR vs clean, dB) - reliable, independent of any detector
| noise | none | mean 3/5/7 | gaussian 3/5/7 | median 3/5/7 |
|---|---|---|---|---|
| Gaussian sigma=20 | 22.53 | 26.20 / 23.67 / 22.10 | **27.23** / 26.10 / 24.90 | 26.32 / 24.66 / 23.11 |
| Salt&pepper 5 % | 17.76 | 24.06 / 22.97 / 21.74 | 24.19 / 24.49 / 23.94 | **29.52** / 25.49 / 23.45 |
Findings: k=3 is best for every filter (images are only ~400 px wide, bigger kernels blur
plate characters). Gaussian k=3 wins on Gaussian noise; median k=3 wins by >5 dB on
salt-and-pepper.

## E1 - point operations (proxy IoU, paired vs "none", mean diff +- SE)
none 0.276 (IoU=0 on 146/303 images) | gamma_1.5 0.288 (+0.013 +- 0.016, not significant) |
stretch_1_99 0.269 (-0.007 +- 0.005) | hist_eq 0.218 (-0.058 +- 0.016, worse) |
clahe 0.233 (-0.042 +- 0.014, worse) | log 0.199 | gamma_0.5 0.234.
Negative has identical IoU to none because Sobel magnitude ignores polarity.
Histogram equalization raises contrast (std 67 -> 75) but amplifies background texture and
hurts detection.

## E3 / E4 (proxy IoU)
Gaussian pre-smoothing k=3/5/7: 0.274 / 0.282 / 0.261. Sharpening: none 0.276, unsharp 0.276,
Laplacian 0.235, gradient 0.209 (sharpening amplifies noise and background edges).

## CAVEAT (state it in the report)
E1, E3, E4 are scored with the temporary `proxy_detect` (baseline IoU only 0.276; it finds
nothing on 48 % of images). Differences below ~0.02 are within noise. Re-run them when
Pipeline A (segmentation.py + morphology.py) is available. E2 does not depend on it.
