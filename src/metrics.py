"""Compare an enhanced image with the sharp (reference) image."""
import cv2
import numpy as np
from skimage.metrics import structural_similarity


def mse(ref, img):
    """Mean Squared Error: average of (difference)^2. Lower = better."""
    d = ref.astype(np.float64) - img.astype(np.float64)
    return float(np.mean(d * d))


def mae(ref, img):
    """Mean Absolute Error: average of |difference|. Lower = better."""
    return float(np.mean(np.abs(ref.astype(np.float64) - img.astype(np.float64))))


def psnr(ref, img, peak=255.0):
    """PSNR = 10 * log10(255^2 / MSE), in dB. Higher = better."""
    m = mse(ref, img)
    return float("inf") if m == 0 else float(10.0 * np.log10(peak * peak / m))


def ssim(ref, img):
    """Structural Similarity: compares brightness, contrast and structure. 1 = identical."""
    return float(structural_similarity(ref, img, data_range=255))


def _edges(img):
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def edge_ssim(ref, img):
    """SSIM between the edge maps (Sobel): how well the letter edges match the reference."""
    a, b = _edges(ref), _edges(img)
    return float(structural_similarity(a, b, data_range=max(a.max(), b.max(), 1e-6)))


def all_metrics(ref, img):
    return {"PSNR": psnr(ref, img), "SSIM": ssim(ref, img), "MSE": mse(ref, img), "MAE": mae(ref, img),
            "EdgeSSIM": edge_ssim(ref, img)}
