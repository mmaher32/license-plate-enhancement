# Grayscale License Plate Image Enhancement

Image Processing course project on the LPBlur dataset.

We take 500 blurred license plate images, convert them to grayscale, apply 4 enhancement
methods (HE, Gamma, Gaussian, Median) and compare each result with the sharp image using
PSNR, SSIM and MSE.

## Team
- محمد ماهر محمد
- محمود احمد ابراهيم
- محمد خالد
- محمد علي
- محمد صابر
- محمد عبده

## Files
| File | What it does |
|---|---|
| `src/enhancement.py` | The 4 methods |
| `src/main.py` | Loads 500 images, applies the methods, computes PSNR/SSIM/MSE, saves tables and figures |
| `src/gui.py` | Window to try the methods on a random plate |
| `src/make_report.py` | Builds `Report.pdf` |
| `results/` | Tables (`.csv`) and figures (`.png`) |

## Run
```
pip install -r requirements.txt
gdown 1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S -O LPBlur.zip
```
Unzip so that the images are in `data/LPBlur/blur` and `data/LPBlur/sharp`, then from the project folder:
```
python src/main.py
python src/make_report.py
python src/gui.py
```

## Result
| Method | PSNR | SSIM | MSE |
|---|---|---|---|
| Blurred (no method) | 22.67 | 0.649 | 573.7 |
| HE | 11.68 | 0.414 | 5714.4 |
| Gamma | 17.67 | 0.606 | 1158.2 |
| Gaussian | 22.68 | 0.651 | 572.9 |
| Median | 22.68 | 0.651 | 573.3 |

Gaussian and Median give a very small gain; none of the 4 methods can remove the motion blur.
