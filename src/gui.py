# Simple demo window:
# pick a random plate, choose a method, and see Blurred | Enhanced | Sharp with PSNR, SSIM, MSE.

import os
import random
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

from enhancement import METHODS, to_gray

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "LPBlur")
NAMES = sorted(os.listdir(os.path.join(DATA_DIR, "blur")))

window = tk.Tk()
window.title("License Plate Enhancement")

blurred = None
sharp = None


def to_photo(image):
    return ImageTk.PhotoImage(Image.fromarray(image))


def update():
    if blurred is None:
        return
    enhanced = METHODS[method.get()](blurred)
    for label, image in [(left, blurred), (middle, enhanced), (right, sharp)]:
        photo = to_photo(image)
        label.config(image=photo)
        label.image = photo            # keep a reference so the picture does not disappear

    b = (peak_signal_noise_ratio(sharp, blurred, data_range=255), structural_similarity(sharp, blurred, data_range=255),
         mean_squared_error(sharp, blurred))
    e = (peak_signal_noise_ratio(sharp, enhanced, data_range=255), structural_similarity(sharp, enhanced, data_range=255),
         mean_squared_error(sharp, enhanced))
    numbers.config(text=f"{'':18}{'PSNR':>8}{'SSIM':>8}{'MSE':>10}\n"
                        f"{'Blurred':18}{b[0]:8.2f}{b[1]:8.3f}{b[2]:10.1f}\n"
                        f"{method.get():18}{e[0]:8.2f}{e[1]:8.3f}{e[2]:10.1f}")


def random_image():
    global blurred, sharp
    name = random.choice(NAMES)
    blurred = to_gray(cv2.imread(os.path.join(DATA_DIR, "blur", name)))
    sharp = to_gray(cv2.imread(os.path.join(DATA_DIR, "sharp", name)))
    image_name.config(text=name)
    update()


# top bar
top = ttk.Frame(window, padding=8)
top.pack(fill="x")
ttk.Button(top, text="Random image", command=random_image).pack(side="left")
ttk.Label(top, text="   Method:").pack(side="left")
method = tk.StringVar(value="HE")
menu = ttk.Combobox(top, textvariable=method, values=list(METHODS), state="readonly", width=10)
menu.pack(side="left")
menu.bind("<<ComboboxSelected>>", lambda event: update())
image_name = ttk.Label(top, text="")
image_name.pack(side="left", padx=10)

# the 3 images
images = ttk.Frame(window, padding=8)
images.pack()
for column, title in enumerate(["Blurred", "Enhanced", "Sharp"]):
    ttk.Label(images, text=title, font=("Segoe UI", 11, "bold")).grid(row=0, column=column)
left, middle, right = tk.Label(images), tk.Label(images), tk.Label(images)
for column, label in enumerate([left, middle, right]):
    label.grid(row=1, column=column, padx=4)

# the numbers
numbers = tk.Label(window, font=("Consolas", 11), justify="left")
numbers.pack(pady=8)

random_image()
window.mainloop()
