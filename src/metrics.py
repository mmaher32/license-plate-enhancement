"""Full-reference quality metrics (enhanced vs. sharp ground truth) + edge/readability proxies."""
import cv2
import numpy as np
from skimage.metrics import structural_similarity


def mse(ref, img):
    d = ref.astype(np.float64) - img.astype(np.float64)
    return float(np.mean(d * d))


def mae(ref, img):
    return float(np.mean(np.abs(ref.astype(np.float64) - img.astype(np.float64))))


def psnr(ref, img, peak=255.0):
    """PSNR = 10 log10(MAX^2 / MSE). Higher = closer to the reference."""
    m = mse(ref, img)
    return float("inf") if m == 0 else float(10.0 * np.log10(peak * peak / m))


def ssim(ref, img):
    """Structural similarity (luminance * contrast * structure), 7x7 window, range [-1, 1]."""
    return float(structural_similarity(ref, img, data_range=255))


def _grad_mag(img):
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def edge_ssim(ref, img):
    """SSIM between the Sobel gradient maps: how well character EDGES match the reference."""
    a, b = _grad_mag(ref), _grad_mag(img)
    rng = max(a.max(), b.max(), 1e-6)
    return float(structural_similarity(a, b, data_range=rng))


def sharpness(img):
    """Variance of the Laplacian: no-reference blur measure (higher = sharper, but also rises with noise)."""
    return float(cv2.Laplacian(img.astype(np.float32), cv2.CV_32F).var())


def noise_sigma(img):
    """Robust noise estimate (Immerkaer 1996): fast estimator of the noise std from a Laplacian-like mask."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = img.shape
    conv = cv2.filter2D(img.astype(np.float32), -1, k)
    return float(np.sqrt(np.pi / 2.0) * np.abs(conv[1:-1, 1:-1]).sum() / (6.0 * (w - 2) * (h - 2)))


def rms_contrast(img):
    return float(img.astype(np.float64).std())


def all_metrics(ref, img):
    return {
        "PSNR": psnr(ref, img), "SSIM": ssim(ref, img), "MSE": mse(ref, img), "MAE": mae(ref, img),
        "EdgeSSIM": edge_ssim(ref, img), "Sharpness": sharpness(img),
        "Noise": noise_sigma(img), "Contrast": rms_contrast(img),
    }
