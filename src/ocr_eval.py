"""Readability evaluation with OCR (EasyOCR, English model, plate alphabet only).

LPBlur has no text labels, so the OCR reading of the SHARP image is used as the
pseudo ground truth. For every method we compare the OCR reading of the enhanced
image with it using a character similarity (1 - normalised Levenshtein distance).
Plates whose sharp reading has < 5 characters are skipped (unreliable ground truth).

Run:  python src/ocr_eval.py      (needs results/params.json from run_experiments.py)
"""
import json
import os
import warnings

import pandas as pd

warnings.filterwarnings("ignore")
import easyocr  # noqa: E402

import data  # noqa: E402
import methods as M  # noqa: E402
from run_experiments import ORDER, OUT  # noqa: E402

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"  # Chinese plates never use I and O


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_similarity(pred, gt):
    if not gt and not pred:
        return 1.0
    return 1.0 - levenshtein(pred, gt) / max(len(pred), len(gt))


def main():
    with open(os.path.join(OUT, "params.json")) as f:
        p = json.load(f)
    p["clahe_tile"] = tuple(p["clahe_tile"])
    fns = {"Blurred": lambda x: x, **M.build_methods(p)}
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    read = lambda img: "".join(reader.recognize(img, detail=0, allowlist=ALPHABET)).replace(" ", "")

    _, test = data.make_split()
    rows = []
    for k, (name, b, s) in enumerate(test):
        bl, sh = data.load_pair(b, s)
        gt = read(sh)
        if len(gt) < 5:
            continue
        for m, fn in fns.items():
            pred = read(fn(bl))
            rows.append({"name": name, "lighting": data.lighting(bl), "method": m, "gt_sharp_ocr": gt,
                         "pred": pred, "char_sim": char_similarity(pred, gt), "exact": pred == gt})
        if k % 50 == 0:
            print(f"{k}/{len(test)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "ocr_per_image.csv"), index=False, encoding="utf-8")
    tab = df.groupby("method").agg(char_similarity=("char_sim", "mean"), exact_match=("exact", "mean")).reindex(ORDER)
    by_l = df.pivot_table(index="method", columns="lighting", values="char_sim", aggfunc="mean").reindex(ORDER)
    tab = tab.join(by_l.add_prefix("char_sim_"))
    tab["n_plates"] = df.groupby("method").size().reindex(ORDER)
    tab.round(4).to_csv(os.path.join(OUT, "table_ocr.csv"))
    print(tab.round(4))


if __name__ == "__main__":
    main()
