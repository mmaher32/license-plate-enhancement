"""Simple Tkinter demo: open a blurred plate, pick a method, tweak its parameters,
see Blurred | Enhanced | Sharp side by side with PSNR / SSIM / MSE.

Run:  python src/gui.py
"""
import json
import os
import random
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
from PIL import Image, ImageTk

try:  # crisp rendering on Windows high-DPI screens
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

import data
import methods as M
from metrics import mse, psnr, ssim

HERE = os.path.dirname(__file__)
PARAMS_FILE = os.path.join(HERE, "..", "results", "params.json")
SCALE = 1.3

# slider definitions: param -> (label, min, max, step)
SLIDERS = {
    "clahe_clip": ("CLAHE clip limit", 0.5, 8.0, 0.1),
    "gamma_target": ("Gamma: target mean", 0.1, 0.7, 0.01),
    "gauss_sigma": ("Gaussian sigma", 0.3, 4.0, 0.1),
    "usm_sigma": ("Unsharp sigma", 0.5, 6.0, 0.1),
    "usm_amount": ("Unsharp amount", 0.0, 3.0, 0.05),
    "wiener_len": ("Wiener PSF length (px)", 1, 61, 1),
    "wiener_angle": ("Wiener PSF angle (deg)", -30, 30, 1),
    "wiener_k": ("Wiener K (noise/signal)", 0.005, 1.0, 0.005),
    "retinex_sigma": ("Retinex sigma", 10, 300, 5),
}
METHOD_PARAMS = {
    "HE": [], "Median": [],
    "CLAHE": ["clahe_clip"], "Gamma": ["gamma_target"], "Gaussian": ["gauss_sigma"],
    "Unsharp": ["usm_sigma", "usm_amount"], "Median+Unsharp": ["usm_sigma", "usm_amount"],
    "Wiener": ["wiener_len", "wiener_k", "wiener_angle"],
    "Wiener+CLAHE": ["wiener_len", "wiener_k", "clahe_clip"],
    "Retinex": ["retinex_sigma"],
}


def load_tuned():
    p = dict(M.DEFAULT_PARAMS)
    if os.path.exists(PARAMS_FILE):
        with open(PARAMS_FILE) as f:
            p.update(json.load(f))
    p["clahe_tile"] = tuple(p["clahe_tile"])
    return p


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("License Plate Enhancement - LPBlur (grayscale)")
        self.tuned = load_tuned()
        self.params = dict(self.tuned)
        self.blur = self.sharp = None
        self.name = ""
        self._photos = []

        top = ttk.Frame(self, padding=6); top.pack(fill="x")
        ttk.Button(top, text="Open blurred image...", command=self.open_file).pack(side="left")
        ttk.Button(top, text="Random dataset image", command=self.random_image).pack(side="left", padx=4)
        ttk.Label(top, text="   Method:").pack(side="left")
        self.method = tk.StringVar(value="CLAHE")
        cb = ttk.Combobox(top, textvariable=self.method, values=list(METHOD_PARAMS), state="readonly", width=16)
        cb.pack(side="left"); cb.bind("<<ComboboxSelected>>", lambda e: self.build_sliders())
        ttk.Button(top, text="Reset to tuned parameters", command=self.reset).pack(side="left", padx=6)
        self.file_lbl = ttk.Label(top, text=""); self.file_lbl.pack(side="left", padx=8)

        imgs = ttk.Frame(self, padding=6); imgs.pack()
        self.panels = []
        for i, t in enumerate(["Blurred input", "Enhanced", "Sharp reference"]):
            ttk.Label(imgs, text=t, font=("Segoe UI", 10, "bold")).grid(row=0, column=i)
            lbl = tk.Label(imgs, bg="#222")
            lbl.grid(row=1, column=i, padx=4); self.panels.append(lbl)

        self.slider_frame = ttk.Frame(self, padding=6); self.slider_frame.pack(fill="x")
        self.metrics = tk.Text(self, height=5, width=95, font=("Consolas", 10), relief="flat", bg=self.cget("bg"))
        self.metrics.pack(padx=8, pady=(0, 8))

        self.build_sliders()
        self.random_image()

    # ------------------------------------------------------------ input
    def set_images(self, blur_path):
        self.blur = M.to_gray(cv2.imread(blur_path))
        sharp_path = os.path.join(os.path.dirname(os.path.dirname(blur_path)), "sharp", os.path.basename(blur_path))
        self.sharp = M.to_gray(cv2.imread(sharp_path)) if os.path.exists(sharp_path) else None
        self.name = os.path.basename(blur_path)
        light = data.lighting(self.blur)
        self.file_lbl.config(text=f"{self.name}  ({light}, mean={self.blur.mean():.0f})")
        self.update_view()

    def open_file(self):
        f = filedialog.askopenfilename(initialdir=os.path.join(data.ROOT, "blur"),
                                       filetypes=[("Images", "*.jpg *.png *.bmp")])
        if f:
            self.set_images(f)

    def random_image(self):
        _, test = data.make_split()
        self.set_images(random.choice(test)[1])

    # ------------------------------------------------------------ parameters
    def build_sliders(self):
        for w in self.slider_frame.winfo_children():
            w.destroy()
        keys = METHOD_PARAMS[self.method.get()]
        if not keys:
            ttk.Label(self.slider_frame, text="(this method has no parameters)").pack(anchor="w")
        for k in keys:
            label, lo, hi, step = SLIDERS[k]
            row = ttk.Frame(self.slider_frame); row.pack(fill="x")
            ttk.Label(row, text=label, width=26).pack(side="left")
            var = tk.DoubleVar(value=self.params[k])
            val_lbl = ttk.Label(row, text=f"{self.params[k]:g}", width=7)
            s = tk.Scale(row, from_=lo, to=hi, resolution=step, orient="horizontal", variable=var,
                         showvalue=False, length=420)
            s.pack(side="left"); val_lbl.pack(side="left")
            s.bind("<ButtonRelease-1>", lambda e, k=k, v=var, l=val_lbl: self.on_slider(k, v, l))
            s.bind("<KeyRelease>", lambda e, k=k, v=var, l=val_lbl: self.on_slider(k, v, l))
        self.update_view()

    def on_slider(self, k, var, lbl):
        v = var.get()
        self.params[k] = int(v) if k == "wiener_len" else v
        lbl.config(text=f"{self.params[k]:g}")
        self.update_view()

    def reset(self):
        self.params = dict(self.tuned)
        self.build_sliders()

    # ------------------------------------------------------------ output
    def show(self, panel, img):
        h, w = img.shape
        im = Image.fromarray(img).resize((int(w * SCALE), int(h * SCALE)), Image.LANCZOS)
        ph = ImageTk.PhotoImage(im)
        self._photos.append(ph)
        panel.config(image=ph, width=ph.width(), height=ph.height())

    def update_view(self):
        if self.blur is None:
            return
        self._photos = []
        out = M.build_methods(self.params)[self.method.get()](self.blur)
        self.show(self.panels[0], self.blur)
        self.show(self.panels[1], out)
        if self.sharp is not None:
            self.show(self.panels[2], self.sharp)
        else:
            self.panels[2].config(image="", text="no reference found", fg="white", width=40, height=10)

        self.metrics.config(state="normal"); self.metrics.delete("1.0", "end")
        if self.sharp is None:
            self.metrics.insert("end", "No sharp reference -> full-reference metrics unavailable.")
        else:
            b = (psnr(self.sharp, self.blur), ssim(self.sharp, self.blur), mse(self.sharp, self.blur))
            e = (psnr(self.sharp, out), ssim(self.sharp, out), mse(self.sharp, out))
            self.metrics.insert("end", f"{'':22s}{'PSNR (dB)':>12s}{'SSIM':>10s}{'MSE':>12s}\n")
            self.metrics.insert("end", f"{'Blurred vs sharp':22s}{b[0]:12.2f}{b[1]:10.4f}{b[2]:12.1f}\n")
            self.metrics.insert("end", f"{self.method.get() + ' vs sharp':22s}{e[0]:12.2f}{e[1]:10.4f}{e[2]:12.1f}\n")
            self.metrics.insert("end", f"{'Change':22s}{e[0] - b[0]:+12.2f}{e[1] - b[1]:+10.4f}{e[2] - b[2]:+12.1f}\n")
        self.metrics.config(state="disabled")


if __name__ == "__main__":
    App().mainloop()
