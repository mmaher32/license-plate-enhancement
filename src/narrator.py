"""Always-on-top caption window used for the live demo: shows the text of narration.txt (refreshes every 300 ms)."""
import ctypes
import os
import tkinter as tk

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

FILE = os.path.join(os.path.dirname(__file__), "..", "narration.txt")

root = tk.Tk()
root.title("Demo - شرح")
root.attributes("-topmost", True)
root.configure(bg="#111")
lbl = tk.Label(root, text="", font=("Segoe UI", 17), fg="#ffe14d", bg="#111", justify="right",
               wraplength=1350, padx=20, pady=14, anchor="e")
lbl.pack(fill="both", expand=True)
last = [None]


def tick():
    try:
        with open(FILE, encoding="utf-8") as f:
            t = f.read().strip()
    except OSError:
        t = ""
    if t != last[0]:
        last[0] = t
        lbl.config(text=t)
    root.after(300, tick)


root.update_idletasks()
import sys
root.geometry(sys.argv[1] if len(sys.argv) > 1 else f"1300x230+{(root.winfo_screenwidth() - 1300) // 2}+{root.winfo_screenheight() - 330}")
tick()
root.mainloop()
