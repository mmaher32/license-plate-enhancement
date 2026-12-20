# Grayscale License Plate Image Enhancement

Image Processing course project on the LPBlur dataset.

500 blurred license plate images are converted to grayscale, enhanced with 4 methods
(HE, Gamma, Gaussian, Median) and compared with the sharp image using PSNR, SSIM and MSE.

## Team
- محمد ماهر محمد
- محمود احمد ابراهيم
- محمد خالد
- محمد علي
- محمد صابر
- محمد عبده

## Files
- `project.ipynb`: all the code and results
- `gui.py`: a small window to try the 4 methods on a random plate
- `Report.pdf`: the report

## Run
1. `pip install -r requirements.txt`
2. Download LPBlur (`gdown 1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S`) and unzip it so the images are in `data/LPBlur/blur` and `data/LPBlur/sharp`
3. Open `project.ipynb` and run all cells

## Result (500 images)
| Method | PSNR | SSIM | MSE |
|---|---|---|---|
| Blurred (no method) | 22.67 | 0.649 | 573.7 |
| HE | 11.68 | 0.414 | 5714.4 |
| Gamma | 17.67 | 0.606 | 1158.2 |
| Gaussian | 22.68 | 0.651 | 572.9 |
| Median | 22.68 | 0.651 | 573.3 |
