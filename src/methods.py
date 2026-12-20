"""Classical grayscale enhancement / restoration methods.

Every function takes a uint8 grayscale image (H x W) and returns a uint8 image
of the same shape, so all methods can be compared with the same metrics.
"""
import cv2
import numpy as np
from skimage.restoration import wiener as sk_wiener


def to_gray(bgr):
    """Same luminance transform (ITU-R BT.601: 0.299R + 0.587G + 0.114B) for blurred and sharp."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _clip_u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- point processing
def histogram_equalization(img):
    """Global HE: maps the CDF of the intensities to a uniform distribution."""
    return cv2.equalizeHist(img)


def clahe(img, clip_limit=2.0, tile=(4, 8)):
    """Contrast Limited Adaptive HE: HE per tile with clipped histogram (limits noise boost).
    tile is (rows, cols); plates are 2:1 wide so we use more columns than rows."""
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile[1], tile[0]))
    return op.apply(img)


def gamma_correction(img, gamma=0.7):
    """s = 255 * (r/255)^gamma. gamma < 1 brightens dark (low-light) images."""
    lut = _clip_u8(255.0 * (np.arange(256) / 255.0) ** gamma)
    return cv2.LUT(img, lut)


def adaptive_gamma(img, target_mean=0.45):
    """Gamma chosen per image so that the mean intensity moves to target_mean.
    gamma = log(target) / log(mean). Bright images get gamma > 1, dark ones gamma < 1."""
    m = float(np.clip(img.mean() / 255.0, 1e-3, 0.999))
    g = float(np.clip(np.log(target_mean) / np.log(m), 0.3, 3.0))
    return gamma_correction(img, g)


# ---------------------------------------------------------------- spatial filtering
def gaussian_filter(img, ksize=3, sigma=0.8):
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def median_filter(img, ksize=3):
    return cv2.medianBlur(img, ksize)


def unsharp_masking(img, sigma=1.5, amount=1.0):
    """g = f + amount * (f - blur(f)). Adds back the high-frequency detail (edges)."""
    f = img.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), sigma)
    return _clip_u8(f + amount * (f - blur))


# ---------------------------------------------------------------- restoration
def motion_psf(length=9, angle=0.0, size=None):
    """Linear motion-blur point spread function: a line of `length` pixels at `angle` degrees."""
    length = max(int(length), 1)
    size = size or (length if length % 2 == 1 else length + 1)
    psf = np.zeros((size, size), np.float32)
    c = size // 2
    psf[c, c - length // 2: c - length // 2 + length] = 1.0
    rot = cv2.getRotationMatrix2D((c, c), angle, 1.0)
    psf = cv2.warpAffine(psf, rot, (size, size), flags=cv2.INTER_LINEAR)
    s = psf.sum()
    return psf / s if s > 0 else psf


def wiener_deconvolution(img, length=9, angle=0.0, balance=0.05):
    """Wiener deconvolution with a linear motion PSF.
    F_hat = H* / (|H|^2 + K) * G, where K (balance) is the noise-to-signal ratio:
    small K = stronger deblurring but more ringing/noise, large K = smoother."""
    f = img.astype(np.float64) / 255.0
    pad = 2 * length
    fp = np.pad(f, pad, mode="reflect")        # reflect padding reduces border ringing
    out = sk_wiener(fp, motion_psf(length, angle), balance, clip=False)
    out = out[pad:-pad, pad:-pad]
    return _clip_u8(out * 255.0)


def single_scale_retinex(img, sigma=30, eps=1.0):
    """SSR: R = log(I) - log(G_sigma * I). Removes slow illumination, keeps reflectance (characters)."""
    f = img.astype(np.float32) + eps
    r = np.log(f) - np.log(cv2.GaussianBlur(f, (0, 0), sigma) + eps)
    r = (r - r.min()) / (r.max() - r.min() + 1e-6)
    return _clip_u8(r * 255.0)


# ---------------------------------------------------------------- method registry
def build_methods(p):
    """p: dict of tuned parameters (from the validation split). Returns name -> function."""
    return {
        "HE": lambda x: histogram_equalization(x),
        "CLAHE": lambda x: clahe(x, p["clahe_clip"], p["clahe_tile"]),
        "Gamma": lambda x: adaptive_gamma(x, p["gamma_target"]),
        "Gaussian": lambda x: gaussian_filter(x, 3, p["gauss_sigma"]),
        "Median": lambda x: median_filter(x, 3),
        "Unsharp": lambda x: unsharp_masking(x, p["usm_sigma"], p["usm_amount"]),
        "Wiener": lambda x: wiener_deconvolution(x, p["wiener_len"], p["wiener_angle"], p["wiener_k"]),
        "Retinex": lambda x: single_scale_retinex(x, p["retinex_sigma"]),
        # combined pipelines: denoise -> deblur/sharpen -> contrast
        "Median+Unsharp": lambda x: unsharp_masking(median_filter(x, 3), p["usm_sigma"], p["usm_amount"]),
        "Wiener+CLAHE": lambda x: clahe(
            wiener_deconvolution(x, p["wiener_len"], p["wiener_angle"], p["wiener_k"]),
            p["clahe_clip"], p["clahe_tile"]),
    }


DEFAULT_PARAMS = {
    "clahe_clip": 2.0, "clahe_tile": (4, 8),
    "gamma_target": 0.45,
    "gauss_sigma": 0.8,
    "usm_sigma": 1.5, "usm_amount": 1.0,
    "wiener_len": 9, "wiener_angle": 0.0, "wiener_k": 0.05,
    "retinex_sigma": 30,
}
