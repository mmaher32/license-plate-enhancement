# License Plate Image Enhancement (LPBlur)

Image Processing course project: making blurred license plate images clearer with classical **grayscale** image processing, and measuring the result with **PSNR, SSIM and MSE**.

**Report:** [Report.pdf](Report.pdf)

## Team

1. Muhammed Maher Mohamed
2. Mahmoud Ahmed Ibrahim
3. Mohamed Khaled
4. Mohamed Ali
5. Mohamed Saber
6. Mohamed Abdo

## What it does

- Uses the [LPBlur dataset](https://github.com/haoyGONG/LPDGAN): pairs of blurred and sharp license plate images.
- 600 random pairs: 100 for choosing the settings, 500 for testing.
- 8 methods: Histogram Equalization, CLAHE, Gamma Correction, Gaussian, Median, Unsharp Masking, Wiener, Retinex (plus 2 combinations).
- Compares every result with the sharp image (PSNR, SSIM, MSE) and checks plate reading with OCR.
- A small GUI to try each method on any plate and see the numbers live.

## Project files

| File | What is inside |
|---|---|
| `src/methods.py` | The enhancement methods |
| `src/metrics.py` | PSNR, SSIM, MSE and other measures |
| `src/data.py` | Loading the dataset, grayscale, choosing the 600 images |
| `src/run_experiments.py` | Runs everything and makes the tables and figures |
| `src/ocr_eval.py` | OCR readability test |
| `src/gui.py` | The demo GUI |
| `src/make_report.py` | Builds `Report.pdf` |
| `results/` | All result tables (CSV) and figures |

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Download the dataset (about 112 MB) into `data/`:

```bash
gdown 1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S -O data/LPBlur.zip
python -c "import zipfile; zipfile.ZipFile('data/LPBlur.zip').extractall('data')"
```

Then:

```bash
python src/gui.py               # the demo (or double-click run_gui.bat on Windows)
python src/run_experiments.py   # all experiments, tables and figures
python src/ocr_eval.py          # OCR test (slow, CPU)
python src/make_report.py       # rebuild Report.pdf
```
