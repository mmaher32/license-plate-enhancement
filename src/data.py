"""LPBlur loading, grayscale conversion and the validation / test split."""
import glob
import os
import random

import cv2

from methods import to_gray

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "LPBlur")
LOW_LIGHT_THRESHOLD = 80  # mean grey level of the BLURRED input below this -> "low-light"


def list_pairs(root=ROOT):
    """Returns sorted list of (name, blur_path, sharp_path). Pairs share the same file name."""
    pairs = []
    for b in sorted(glob.glob(os.path.join(root, "blur", "*.jpg"))):
        name = os.path.basename(b)
        s = os.path.join(root, "sharp", name)
        if os.path.exists(s):
            pairs.append((name, b, s))
    return pairs


def load_pair(blur_path, sharp_path):
    """Both images go through the SAME luminance transform (BT.601)."""
    return to_gray(cv2.imread(blur_path)), to_gray(cv2.imread(sharp_path))


def make_split(n_val=100, n_test=500, seed=42):
    """Random subset of the dataset, split into a validation set (parameter tuning only)
    and a disjoint test set (all reported numbers). Test images are never used for tuning."""
    pairs = list_pairs()
    rng = random.Random(seed)
    chosen = rng.sample(pairs, n_val + n_test)
    return chosen[:n_val], chosen[n_val:]


def lighting(blur_gray):
    return "low-light" if blur_gray.mean() < LOW_LIGHT_THRESHOLD else "normal"
