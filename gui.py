# Simple window to show the project:
# pick a random plate, choose a method, see Blurred | Enhanced | Sharp and the numbers.

import ctypes
import os
import random
import subprocess
import sys

# If this file is started with another Python (for example the Run button in VS Code),
# start it again with the project's Python in .venv, which has all the libraries.
VENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv")
if os.path.isdir(VENV) and os.path.normcase(os.path.abspath(sys.prefix)) != os.path.normcase(VENV):
    sys.exit(subprocess.call([os.path.join(VENV, "Scripts", "pythonw.exe"), os.path.abspath(__file__)]))

import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

ctypes.windll.shcore.SetProcessDpiAwareness(1)      # sharp text on Windows

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "LPBlur")
NAMES = sorted(os.listdir(os.path.join(FOLDER, "blur")))


# ---------------- the 4 methods (same as the notebook) ----------------
def he(img):
    return cv2.equalizeHist(img)

def gamma(img, g=0.7):
    table = np.array([255 * (i / 255) ** g for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)

def gaussian(img):
    return cv2.GaussianBlur(img, (3, 3), 0)

def median(img):
    return cv2.medianBlur(img, 3)

methods = {"HE": he, "Gamma": gamma, "Gaussian": gaussian, "Median": median}


def measure(sharp, img):
    return (peak_signal_noise_ratio(sharp, img, data_range=255),
            structural_similarity(sharp, img, data_range=255),
            mean_squared_error(sharp, img))


# ---------------- colors ----------------
BG = "#F3F4F7"
CARD = "#FFFFFF"
DARK = "#1F2A44"
GREY = "#6B7280"
BLUE = "#2F6FED"
GREEN = "#1E8E3E"
RED = "#C5221F"

window = tk.Tk()
window.title("License Plate Enhancement")
window.configure(bg=BG, padx=24, pady=20)

blurred = sharp = None
current = tk.StringVar(value="HE")


def show(label, img):
    img = cv2.resize(img, (420, 180))
    photo = ImageTk.PhotoImage(Image.fromarray(img))
    label.config(image=photo)
    label.image = photo                 # keep it, or the picture disappears


def update():
    name = current.get()
    enhanced = methods[name](blurred)
    show(img_blur, blurred)
    show(img_enh, enhanced)
    show(img_sharp, sharp)
    title_enh.config(text=name)

    for m, b in method_buttons.items():
        b.config(bg=BLUE if m == name else CARD, fg=CARD if m == name else DARK)

    before = measure(sharp, blurred)
    after = measure(sharp, enhanced)
    values = [before, after]
    for r in range(2):
        cells[r][0].config(text="Blurred" if r == 0 else name)
        cells[r][1].config(text=f"{values[r][0]:.2f} dB")
        cells[r][2].config(text=f"{values[r][1]:.3f}")
        cells[r][3].config(text=f"{values[r][2]:.1f}")

    better = after[1] > before[1]
    verdict.config(text=("Closer to the sharp image (SSIM went up)" if better
                         else "Further from the sharp image (SSIM went down)"),
                   fg=GREEN if better else RED)


def random_plate():
    global blurred, sharp
    name = random.choice(NAMES)
    blurred = cv2.cvtColor(cv2.imread(os.path.join(FOLDER, "blur", name)), cv2.COLOR_BGR2GRAY)
    sharp = cv2.cvtColor(cv2.imread(os.path.join(FOLDER, "sharp", name)), cv2.COLOR_BGR2GRAY)
    light = "dark" if blurred.mean() < 80 else "normal"
    plate_name.config(text=f"{name}   ·   {light} image")
    update()


def pick(name):
    current.set(name)
    update()


# ---------------- header ----------------
tk.Label(window, text="License Plate Enhancement", font=("Segoe UI Semibold", 20), bg=BG, fg=DARK).pack(anchor="w")
tk.Label(window, text="Grayscale · LPBlur dataset", font=("Segoe UI", 11), bg=BG, fg=GREY).pack(anchor="w")

# ---------------- controls ----------------
bar = tk.Frame(window, bg=BG)
bar.pack(fill="x", pady=(16, 12))
tk.Button(bar, text="New random plate", command=random_plate, font=("Segoe UI Semibold", 11),
          bg=DARK, fg=CARD, activebackground=BLUE, activeforeground=CARD,
          relief="flat", padx=14, pady=6, cursor="hand2").pack(side="left")
tk.Label(bar, text="Method:", font=("Segoe UI", 11), bg=BG, fg=GREY).pack(side="left", padx=(24, 8))
method_buttons = {}
for m in methods:
    b = tk.Button(bar, text=m, command=lambda m=m: pick(m), font=("Segoe UI Semibold", 11),
                  relief="flat", padx=14, pady=6, cursor="hand2", bd=0, highlightthickness=0)
    b.pack(side="left", padx=3)
    method_buttons[m] = b
plate_name = tk.Label(bar, text="", font=("Segoe UI", 10), bg=BG, fg=GREY)
plate_name.pack(side="right")

# ---------------- the 3 images ----------------
row = tk.Frame(window, bg=BG)
row.pack()


def card(col, title):
    f = tk.Frame(row, bg=CARD, padx=12, pady=10)
    f.grid(row=0, column=col, padx=6)
    t = tk.Label(f, text=title, font=("Segoe UI Semibold", 12), bg=CARD, fg=DARK)
    t.pack(anchor="w", pady=(0, 6))
    img = tk.Label(f, bg=CARD)
    img.pack()
    return t, img


_, img_blur = card(0, "Blurred (input)")
title_enh, img_enh = card(1, "Enhanced")
_, img_sharp = card(2, "Sharp (reference)")

# ---------------- the numbers ----------------
table = tk.Frame(window, bg=CARD, padx=16, pady=10)
table.pack(pady=(14, 4))
for c, head in enumerate(["", "PSNR", "SSIM", "MSE"]):
    tk.Label(table, text=head, font=("Segoe UI Semibold", 11), bg=CARD, fg=GREY, width=12).grid(row=0, column=c)
cells = [[tk.Label(table, font=("Consolas", 12), bg=CARD, fg=DARK, width=12) for c in range(4)] for r in range(2)]
for r in range(2):
    for c in range(4):
        cells[r][c].grid(row=r + 1, column=c, pady=2)
verdict = tk.Label(window, text="", font=("Segoe UI Semibold", 11), bg=BG)
verdict.pack(pady=(4, 0))
tk.Label(window, text="PSNR and SSIM: higher is better   ·   MSE: lower is better",
         font=("Segoe UI", 9), bg=BG, fg=GREY).pack()

random_plate()
window.mainloop()
