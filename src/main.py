# Main program: runs the whole project and saves the results.
#   Task 1: load 500 image pairs, convert to grayscale, show them, histograms
#   Task 2: apply the 4 methods
#   Task 4: PSNR, SSIM, MSE against the sharp image
# Results are saved in the "results" folder.

import csv
import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

from enhancement import METHODS, to_gray

DATA_DIR = "data/LPBlur"
RESULTS_DIR = "results"
NUM_IMAGES = 500
DARK_LIMIT = 80          # if the mean gray level of the blurred image is below 80 -> dark image

os.makedirs(RESULTS_DIR, exist_ok=True)


def load_images():
    names = sorted(os.listdir(os.path.join(DATA_DIR, "blur")))
    random.seed(42)                       # same 500 images every time we run
    names = random.sample(names, NUM_IMAGES)
    images = []
    for name in names:
        blurred = to_gray(cv2.imread(os.path.join(DATA_DIR, "blur", name)))
        sharp = to_gray(cv2.imread(os.path.join(DATA_DIR, "sharp", name)))
        images.append((name, blurred, sharp))
    return images


def measure(sharp, image):
    psnr = peak_signal_noise_ratio(sharp, image, data_range=255)
    ssim = structural_similarity(sharp, image, data_range=255)
    mse = mean_squared_error(sharp, image)
    return psnr, ssim, mse


# ---------------- Task 1: show the data ----------------
def show_pairs(images):
    fig, ax = plt.subplots(5, 2, figsize=(7, 7.5))
    for i in range(5):
        name, blurred, sharp = images[i]
        ax[i, 0].imshow(blurred, cmap="gray", vmin=0, vmax=255)
        ax[i, 0].set_title("Blurred " + name)
        ax[i, 1].imshow(sharp, cmap="gray", vmin=0, vmax=255)
        ax[i, 1].set_title("Sharp " + name)
        ax[i, 0].axis("off")
        ax[i, 1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "1_pairs.png"))
    plt.close()


def show_histograms(images):
    name, blurred, sharp = images[0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    # histogram of one pair
    ax[0].hist(blurred.ravel(), bins=256, range=(0, 255), alpha=0.6, label="Blurred")
    ax[0].hist(sharp.ravel(), bins=256, range=(0, 255), alpha=0.6, label="Sharp")
    ax[0].set_title("Histogram of one image (" + name + ")")
    ax[0].set_xlabel("gray level")
    ax[0].legend()
    # mean brightness of all 500 blurred images
    means = [b.mean() for _, b, _ in images]
    ax[1].hist(means, bins=40, color="gray")
    ax[1].axvline(DARK_LIMIT, color="red", linestyle="--", label="dark limit = 80")
    ax[1].set_title("Mean brightness of the 500 blurred images")
    ax[1].set_xlabel("mean gray level")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "2_histograms.png"))
    plt.close()


# ---------------- Task 2 + 4: apply methods and measure ----------------
def evaluate(images):
    rows = []
    for name, blurred, sharp in images:
        light = "dark" if blurred.mean() < DARK_LIMIT else "normal"
        psnr, ssim, mse = measure(sharp, blurred)
        rows.append([name, light, "Blurred (no method)", psnr, ssim, mse])
        for method_name, method in METHODS.items():
            psnr, ssim, mse = measure(sharp, method(blurred))
            rows.append([name, light, method_name, psnr, ssim, mse])

    with open(os.path.join(RESULTS_DIR, "results_all_images.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "light", "method", "PSNR", "SSIM", "MSE"])
        writer.writerows(rows)
    return rows


def make_table(rows, light=None):
    # average PSNR, SSIM, MSE of every method (all images, or only dark / normal)
    table = []
    for method_name in ["Blurred (no method)"] + list(METHODS):
        selected = [r for r in rows if r[2] == method_name and (light is None or r[1] == light)]
        psnr = float(np.mean([r[3] for r in selected]))
        ssim = float(np.mean([r[4] for r in selected]))
        mse = float(np.mean([r[5] for r in selected]))
        table.append([method_name, round(psnr, 2), round(ssim, 3), round(mse, 1), len(selected)])
    return table


def save_table(table, file_name):
    with open(os.path.join(RESULTS_DIR, file_name), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "PSNR", "SSIM", "MSE", "images"])
        writer.writerows(table)


# ---------------- 10 examples before / after ----------------
def show_examples(images):
    dark = [x for x in images if x[1].mean() < DARK_LIMIT][:4]
    normal = [x for x in images if x[1].mean() >= DARK_LIMIT][:6]
    examples = normal + dark
    columns = ["Blurred"] + list(METHODS) + ["Sharp"]
    for part in range(2):
        group = examples[part * 5:(part + 1) * 5]
        fig, ax = plt.subplots(5, len(columns), figsize=(15, 7))
        for i, (name, blurred, sharp) in enumerate(group):
            for j, col in enumerate(columns):
                if col == "Blurred":
                    image = blurred
                elif col == "Sharp":
                    image = sharp
                else:
                    image = METHODS[col](blurred)
                ax[i, j].imshow(image, cmap="gray", vmin=0, vmax=255)
                ax[i, j].axis("off")
                if col != "Sharp":
                    psnr, ssim, _ = measure(sharp, image)
                    ax[i, j].set_title(f"{col}\nPSNR {psnr:.1f}  SSIM {ssim:.2f}", fontsize=9)
                else:
                    ax[i, j].set_title("Sharp", fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f"3_examples_{part + 1}.png"), dpi=120)
        plt.close()


if __name__ == "__main__":
    images = load_images()
    print("Loaded", len(images), "image pairs")

    show_pairs(images)
    show_histograms(images)

    rows = evaluate(images)
    tables = {"table_all.csv": make_table(rows),
              "table_normal.csv": make_table(rows, "normal"),
              "table_dark.csv": make_table(rows, "dark")}
    for file_name, table in tables.items():
        save_table(table, file_name)
        print("\n" + file_name)
        for line in table:
            print(line)

    show_examples(images)
    print("\nDone. Results are in the results folder.")
