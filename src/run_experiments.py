"""Runs the whole experiment.

1. Task 1: look at the data (sample pairs, histograms, brightness).
2. Choose the best settings of each method on the 100 validation images.
3. Run every method on the 500 test images and compute PSNR / SSIM / MSE.
4. Save the tables (results/*.csv) and the figures (results/figures/*.png).

Run:  python src/run_experiments.py
"""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data
import methods as M
from metrics import all_metrics, psnr, ssim

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})

ORDER = ["Blurred", "HE", "CLAHE", "Gamma", "Gaussian", "Median", "Unsharp", "Wiener",
         "Retinex", "Median+Unsharp", "Wiener+CLAHE"]


def load_set(pairs):
    return [(name,) + data.load_pair(b, s) for name, b, s in pairs]


# ---------------------------------------------------------------- Task 1: the data
def task1(val, test):
    allset = val + test

    # 5 blurred images next to their sharp images
    fig, ax = plt.subplots(5, 2, figsize=(7, 7.5))
    for i, (name, bl, sh) in enumerate(test[:5]):
        ax[i, 0].imshow(bl, cmap="gray", vmin=0, vmax=255); ax[i, 0].set_title(f"Blurred ({name})")
        ax[i, 1].imshow(sh, cmap="gray", vmin=0, vmax=255); ax[i, 1].set_title("Sharp reference")
    for a in ax.ravel():
        a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "t1_pairs.png")); plt.close()

    # average histogram of blurred vs sharp + brightness of every input
    hb = np.zeros(256); hs = np.zeros(256)
    for _, bl, sh in allset:
        hb += np.bincount(bl.ravel(), minlength=256)
        hs += np.bincount(sh.ravel(), minlength=256)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    ax[0].plot(hb / hb.sum(), label="Blurred"); ax[0].plot(hs / hs.sum(), label="Sharp")
    ax[0].set_title("Average grey-level histogram (600 pairs)"); ax[0].set_xlabel("intensity"); ax[0].legend()
    ax[1].hist([bl.mean() for _, bl, _ in allset], bins=40, color="tab:gray")
    ax[1].axvline(data.LOW_LIGHT_THRESHOLD, color="r", ls="--", label=f"low-light threshold = {data.LOW_LIGHT_THRESHOLD}")
    ax[1].set_title("Mean brightness of blurred inputs"); ax[1].set_xlabel("mean intensity"); ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "t1_histograms.png")); plt.close()

    rows = [{"name": name, "lighting": data.lighting(bl), "mean_blur": bl.mean(), "mean_sharp": sh.mean(),
             "std_blur": bl.std(), "std_sharp": sh.std(), "PSNR": psnr(sh, bl), "SSIM": ssim(sh, bl)}
            for name, bl, sh in allset]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "t1_dataset_stats.csv"), index=False)
    summary = df.groupby("lighting")[["mean_blur", "mean_sharp", "std_blur", "std_sharp", "PSNR", "SSIM"]].mean()
    summary["count"] = df.groupby("lighting").size()
    summary.round(3).to_csv(os.path.join(OUT, "t1_summary.csv"))
    print(summary.round(3))


# ---------------------------------------------------------------- choosing settings (validation only)
GRIDS = {
    "CLAHE": dict(clahe_clip=[1.0, 1.5, 2.0, 3.0, 4.0], clahe_tile=[(2, 4), (4, 8), (8, 16)]),
    "Gamma": dict(gamma_target=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5]),
    "Gaussian": dict(gauss_sigma=[0.5, 0.8, 1.0, 1.5, 2.0]),
    "Unsharp": dict(usm_sigma=[1.0, 2.0, 3.0, 5.0], usm_amount=[0.2, 0.3, 0.6, 1.0, 1.5]),
    "Wiener": dict(wiener_len=[3, 5, 9, 15, 21, 31, 41], wiener_k=[0.02, 0.05, 0.1, 0.3, 1.0]),
    "Retinex": dict(retinex_sigma=[30, 60, 100, 150, 250]),
}


def tune(val):
    """Try every combination in GRIDS and keep the one with the highest mean SSIM on the validation images."""
    p = dict(M.DEFAULT_PARAMS)
    log = []
    for method, grid in GRIDS.items():
        best, best_cfg = -1, None
        keys = list(grid)
        for combo in itertools.product(*[grid[k] for k in keys]):
            cand = dict(p); cand.update(zip(keys, combo))
            fn = M.build_methods(cand)[method]
            s = float(np.mean([ssim(sh, fn(bl)) for _, bl, sh in val]))
            log.append({"method": method, **dict(zip(keys, map(str, combo))), "val_SSIM": s})
            if s > best:
                best, best_cfg = s, dict(zip(keys, combo))
        p.update(best_cfg)
        print(f"  {method:9s} best {best_cfg}  val SSIM={best:.4f}")
    pd.DataFrame(log).to_csv(os.path.join(OUT, "tuning_log.csv"), index=False)
    with open(os.path.join(OUT, "params.json"), "w") as f:
        json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}, f, indent=2)
    return p


# ---------------------------------------------------------------- evaluation on the test images
def evaluate(test, p):
    fns = {"Blurred": lambda x: x, **M.build_methods(p)}
    rows = []
    for name, bl, sh in test:
        light = data.lighting(bl)
        for m, fn in fns.items():
            rows.append({"name": name, "lighting": light, "method": m, **all_metrics(sh, fn(bl))})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "test_per_image.csv"), index=False)

    tab = df.groupby("method")[["PSNR", "SSIM", "MSE", "MAE", "EdgeSSIM"]].mean().reindex(ORDER)
    tab["dPSNR"] = tab["PSNR"] - tab.loc["Blurred", "PSNR"]
    tab["dSSIM"] = tab["SSIM"] - tab.loc["Blurred", "SSIM"]
    tab.round(4).to_csv(os.path.join(OUT, "table_overall.csv"))

    by_light = df.pivot_table(index="method", columns="lighting", values=["PSNR", "SSIM", "MSE", "EdgeSSIM"],
                              aggfunc="mean").reindex(ORDER)
    by_light.round(4).to_csv(os.path.join(OUT, "table_by_lighting.csv"))
    print(tab.round(3)); print(by_light.round(3))
    return tab


# ---------------------------------------------------------------- figures for the report
def figures(test, p, tab):
    fns = {"Blurred": lambda x: x, **M.build_methods(p)}

    # 10 examples (6 normal + 4 dark): methods as rows, plates as columns
    lows = [t for t in test if data.lighting(t[1]) == "low-light"][:4]
    norms = [t for t in test if data.lighting(t[1]) == "normal"][:10 - len(lows)]
    examples = norms + lows
    rows_m = ["Sharp"] + ORDER
    for part in range(2):
        ex = examples[part * 5:(part + 1) * 5]
        fig, ax = plt.subplots(len(rows_m), len(ex), figsize=(len(ex) * 2.3, len(rows_m) * 1.08))
        for j, (name, bl, sh) in enumerate(ex):
            for i, m in enumerate(rows_m):
                img = sh if m == "Sharp" else fns[m](bl)
                a = ax[i, j]; a.imshow(img, cmap="gray", vmin=0, vmax=255)
                a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values():
                    sp.set_visible(False)
                if m != "Sharp":
                    a.text(4, 142, f"PSNR {psnr(sh, img):.1f} | SSIM {ssim(sh, img):.2f}", color="yellow", fontsize=6.5,
                           bbox=dict(facecolor="black", alpha=.6, pad=0.6, lw=0))
                if j == 0:
                    a.set_ylabel(m, fontsize=8, rotation=0, ha="right", va="center")
                if i == 0:
                    a.set_title(f"{name.replace('.jpg', '')} ({data.lighting(bl)})", fontsize=8)
        plt.suptitle(f"Visual comparison, test plates {part * 5 + 1}-{part * 5 + len(ex)}", fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(FIG, f"examples_{part + 1}.png"), dpi=150); plt.close()

    # PSNR / SSIM / MSE as bar charts
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, m in zip(ax, ["PSNR", "SSIM", "MSE"]):
        colors = ["tab:gray" if k == "Blurred" else "tab:blue" for k in tab.index]
        a.bar(range(len(tab)), tab[m], color=colors)
        a.set_xticks(range(len(tab))); a.set_xticklabels(tab.index, rotation=60, ha="right")
        a.axhline(tab.loc["Blurred", m], color="k", ls="--", lw=.8)
        a.set_title(f"Mean {m} on test set ({'lower' if m == 'MSE' else 'higher'} = better)")
        if m != "MSE":
            lo = tab[m].min(); a.set_ylim(lo - 0.05 * abs(lo), tab[m].max() * 1.02)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "metrics_bars.png")); plt.close()

    # strong Wiener settings create ringing
    name, bl, sh = examples[1]
    fig, ax = plt.subplots(1, 5, figsize=(13, 2.3))
    shows = [("Blurred", bl), ("Wiener L=21 K=0.05", M.wiener_deconvolution(bl, 21, 0, 0.05)),
             ("Wiener L=31 K=0.3", M.wiener_deconvolution(bl, 31, 0, 0.3)),
             ("Wiener (tuned)", fns["Wiener"](bl)), ("Sharp", sh)]
    for a, (title, img) in zip(ax, shows):
        a.imshow(img, cmap="gray", vmin=0, vmax=255); a.axis("off")
        a.set_title(title if title == "Sharp" else f"{title}\nPSNR {psnr(sh, img):.1f}  SSIM {ssim(sh, img):.2f}", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "wiener_ringing.png"), dpi=150); plt.close()


if __name__ == "__main__":
    val_pairs, test_pairs = data.make_split()
    val, test = load_set(val_pairs), load_set(test_pairs)
    print(f"validation = {len(val)}, test = {len(test)}")
    pd.DataFrame({"name": [n for n, *_ in val_pairs]}).to_csv(os.path.join(OUT, "split_validation.csv"), index=False)
    pd.DataFrame({"name": [n for n, *_ in test_pairs]}).to_csv(os.path.join(OUT, "split_test.csv"), index=False)
    print("== Task 1"); task1(val, test)
    print("== Choosing settings on validation"); params = tune(val)
    print("== Evaluation on test"); tab = evaluate(test, params)
    print("== Figures"); figures(test, params, tab)
    print("done")
