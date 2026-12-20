"""Full experiment: Task 1 (data analysis), parameter tuning on the validation split,
Task 2-4 (enhancement + PSNR/SSIM/MSE evaluation on the test split) and all figures.

Run:  python src/run_experiments.py
Outputs go to results/ (CSV tables, params.json, figures/*.png).
"""
import itertools
import json
import os
import time

import cv2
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
    out = []
    for name, b, s in pairs:
        bl, sh = data.load_pair(b, s)
        out.append((name, bl, sh))
    return out


# ============================================================== Task 1: dataset analysis
def task1(val, test):
    allset = val + test
    # sample pairs
    fig, ax = plt.subplots(5, 2, figsize=(7, 7.5))
    for i, (name, bl, sh) in enumerate(test[:5]):
        ax[i, 0].imshow(bl, cmap="gray", vmin=0, vmax=255); ax[i, 0].set_title(f"Blurred ({name})")
        ax[i, 1].imshow(sh, cmap="gray", vmin=0, vmax=255); ax[i, 1].set_title("Sharp reference")
    for a in ax.ravel(): a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "t1_pairs.png")); plt.close()

    # average intensity histograms
    hb = np.zeros(256); hs = np.zeros(256)
    for _, bl, sh in allset:
        hb += np.bincount(bl.ravel(), minlength=256); hs += np.bincount(sh.ravel(), minlength=256)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    ax[0].plot(hb / hb.sum(), label="Blurred"); ax[0].plot(hs / hs.sum(), label="Sharp")
    ax[0].set_title("Average grey-level histogram (600 pairs)"); ax[0].set_xlabel("intensity"); ax[0].legend()
    means = [bl.mean() for _, bl, _ in allset]
    ax[1].hist(means, bins=40, color="tab:gray"); ax[1].axvline(data.LOW_LIGHT_THRESHOLD, color="r", ls="--",
                                                                 label=f"low-light threshold = {data.LOW_LIGHT_THRESHOLD}")
    ax[1].set_title("Mean brightness of blurred inputs"); ax[1].set_xlabel("mean intensity"); ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "t1_histograms.png")); plt.close()

    # single-pair histogram + gradient profile: shows blur flattens edges, contrast is similar
    name, bl, sh = test[0]
    fig, ax = plt.subplots(1, 3, figsize=(11, 2.8))
    ax[0].hist(bl.ravel(), 64, alpha=.6, label="Blurred"); ax[0].hist(sh.ravel(), 64, alpha=.6, label="Sharp")
    ax[0].set_title(f"Histogram ({name})"); ax[0].legend()
    r = bl.shape[0] // 2
    ax[1].plot(bl[r], label="Blurred"); ax[1].plot(sh[r], label="Sharp")
    ax[1].set_title("Intensity profile along the middle row"); ax[1].legend()
    spec = lambda x: np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x.astype(float))))).mean(0)
    ax[2].plot(spec(bl), label="Blurred"); ax[2].plot(spec(sh), label="Sharp")
    ax[2].set_title("Horizontal frequency spectrum (log)"); ax[2].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "t1_degradation.png")); plt.close()

    rows = []
    for name, bl, sh in allset:
        rows.append({"name": name, "lighting": data.lighting(bl), "mean_blur": bl.mean(), "mean_sharp": sh.mean(),
                     "std_blur": bl.std(), "std_sharp": sh.std(), "PSNR": psnr(sh, bl), "SSIM": ssim(sh, bl)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "t1_dataset_stats.csv"), index=False)
    summary = df.groupby("lighting")[["mean_blur", "mean_sharp", "std_blur", "std_sharp", "PSNR", "SSIM"]].mean()
    summary["count"] = df.groupby("lighting").size()
    summary.round(3).to_csv(os.path.join(OUT, "t1_summary.csv"))
    print(summary.round(3))


# ============================================================== parameter tuning (validation only)
GRIDS = {
    "CLAHE": dict(clahe_clip=[1.0, 1.5, 2.0, 3.0, 4.0], clahe_tile=[(2, 4), (4, 8), (8, 16)]),
    "Gamma": dict(gamma_target=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5]),
    "Gaussian": dict(gauss_sigma=[0.5, 0.8, 1.0, 1.5, 2.0]),
    "Unsharp": dict(usm_sigma=[1.0, 2.0, 3.0, 5.0], usm_amount=[0.2, 0.3, 0.6, 1.0, 1.5]),
    "Wiener": dict(wiener_len=[3, 5, 9, 15, 21, 31, 41], wiener_k=[0.02, 0.05, 0.1, 0.3, 1.0]),
    "Retinex": dict(retinex_sigma=[30, 60, 100, 150, 250]),
}


def score(pairs, fn):
    """Tuning objective: mean SSIM against the sharp reference (structure, not only pixels)."""
    return float(np.mean([ssim(sh, fn(bl)) for _, bl, sh in pairs]))


def tune(val):
    p = dict(M.DEFAULT_PARAMS)
    log = []
    for method, grid in GRIDS.items():
        best, best_cfg = -1, None
        keys = list(grid)
        for combo in itertools.product(*[grid[k] for k in keys]):
            cand = dict(p); cand.update(zip(keys, combo))
            s = score(val, M.build_methods(cand)[method])
            log.append({"method": method, **dict(zip(keys, map(str, combo))), "val_SSIM": s})
            if s > best:
                best, best_cfg = s, dict(zip(keys, combo))
        p.update(best_cfg)
        print(f"  {method:9s} best {best_cfg}  val SSIM={best:.4f}")
    pd.DataFrame(log).to_csv(os.path.join(OUT, "tuning_log.csv"), index=False)
    with open(os.path.join(OUT, "params.json"), "w") as f:
        json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}, f, indent=2)
    return p


# ============================================================== Task 2-4: evaluation on test
def evaluate(test, p):
    fns = {"Blurred": lambda x: x, **M.build_methods(p)}
    rows, times = [], {k: 0.0 for k in fns}
    for name, bl, sh in test:
        light = data.lighting(bl)
        for m, fn in fns.items():
            t = time.perf_counter(); out = fn(bl); times[m] += time.perf_counter() - t
            rows.append({"name": name, "lighting": light, "method": m, **all_metrics(sh, out)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "test_per_image.csv"), index=False)

    cols = ["PSNR", "SSIM", "MSE", "MAE", "EdgeSSIM", "Sharpness", "Noise", "Contrast"]
    tab = df.groupby("method")[cols].mean().reindex(ORDER)
    tab["ms/img"] = pd.Series({k: 1000 * v / len(test) for k, v in times.items()})
    base = tab.loc["Blurred"]
    tab["dPSNR"] = tab["PSNR"] - base["PSNR"]; tab["dSSIM"] = tab["SSIM"] - base["SSIM"]
    tab.round(4).to_csv(os.path.join(OUT, "table_overall.csv"))

    std = df.groupby("method")[["PSNR", "SSIM", "MSE"]].std().reindex(ORDER)
    std.round(4).to_csv(os.path.join(OUT, "table_overall_std.csv"))
    by_light = df.pivot_table(index="method", columns="lighting", values=["PSNR", "SSIM", "MSE", "EdgeSSIM"],
                              aggfunc="mean").reindex(ORDER)
    by_light.round(4).to_csv(os.path.join(OUT, "table_by_lighting.csv"))
    # % of test images where the method improves SSIM over the blurred input
    piv = df.pivot_table(index="name", columns="method", values="SSIM")
    win = {m: float((piv[m] > piv["Blurred"]).mean() * 100) for m in ORDER if m != "Blurred"}
    pd.Series(win, name="% images SSIM improved").round(1).to_csv(os.path.join(OUT, "table_win_rate.csv"))
    print(tab.round(3)); print(by_light.round(3))
    return df, tab, by_light


def figures(test, p, df, tab, by_light):
    fns = {"Blurred": lambda x: x, **M.build_methods(p)}
    # 10 visual examples: pick a mix of normal and low-light test images
    lows = [t for t in test if data.lighting(t[1]) == "low-light"][:4]
    norms = [t for t in test if data.lighting(t[1]) == "normal"][:10 - len(lows)]
    examples = norms + lows
    rows_m = ["Sharp"] + ORDER          # methods as rows, plates as columns -> large readable tiles
    for part in range(2):
        ex = examples[part * 5:(part + 1) * 5]
        fig, ax = plt.subplots(len(rows_m), len(ex), figsize=(len(ex) * 2.3, len(rows_m) * 1.08))
        for j, (name, bl, sh) in enumerate(ex):
            for i, m in enumerate(rows_m):
                img = sh if m == "Sharp" else fns[m](bl)
                a = ax[i, j]; a.imshow(img, cmap="gray", vmin=0, vmax=255)
                a.set_xticks([]); a.set_yticks([])
                for sp in a.spines.values(): sp.set_visible(False)
                if m != "Sharp":
                    a.text(4, 142, f"PSNR {psnr(sh, img):.1f} | SSIM {ssim(sh, img):.2f}", color="yellow", fontsize=6.5,
                           bbox=dict(facecolor="black", alpha=.6, pad=0.6, lw=0))
                if j == 0: a.set_ylabel(m, fontsize=8, rotation=0, ha="right", va="center")
                if i == 0: a.set_title(f"{name.replace('.jpg', '')} ({data.lighting(bl)})", fontsize=8)
        plt.suptitle(f"Visual comparison, test plates {part * 5 + 1}-{part * 5 + len(ex)}", fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(FIG, f"examples_{part + 1}.png"), dpi=150); plt.close()

    # one large example for detail
    name, bl, sh = examples[0]
    sel = ["Blurred", "CLAHE", "Gamma", "Unsharp", "Wiener", "Wiener+CLAHE", "Median+Unsharp", "Sharp"]
    fig, ax = plt.subplots(2, 4, figsize=(11, 3.6))
    for a, m in zip(ax.ravel(), sel):
        img = sh if m == "Sharp" else fns[m](bl)
        a.imshow(img, cmap="gray", vmin=0, vmax=255); a.axis("off")
        a.set_title(m if m == "Sharp" else f"{m}  PSNR {psnr(sh, img):.1f} / SSIM {ssim(sh, img):.2f}", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "example_large.png"), dpi=150); plt.close()

    # bar charts of the 3 required metrics
    t = tab.drop(columns=[]).reindex(ORDER)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, m in zip(ax, ["PSNR", "SSIM", "MSE"]):
        colors = ["tab:gray" if k == "Blurred" else "tab:blue" for k in t.index]
        a.bar(range(len(t)), t[m], color=colors); a.set_xticks(range(len(t))); a.set_xticklabels(t.index, rotation=60, ha="right")
        a.axhline(t.loc["Blurred", m], color="k", ls="--", lw=.8); a.set_title(f"Mean {m} on test set ({'lower' if m == 'MSE' else 'higher'} = better)")
        if m != "MSE":
            lo = t[m].min(); a.set_ylim(lo - 0.05 * abs(lo), t[m].max() * 1.02)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "metrics_bars.png")); plt.close()

    # lighting comparison
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for a, m in zip(ax, ["PSNR", "SSIM"]):
        bl_ = by_light[m]
        x = np.arange(len(bl_)); w = .38
        a.bar(x - w / 2, bl_["normal"], w, label="normal"); a.bar(x + w / 2, bl_["low-light"], w, label="low-light")
        a.set_xticks(x); a.set_xticklabels(bl_.index, rotation=60, ha="right"); a.set_title(f"{m} by lighting condition"); a.legend()
        lo = bl_.min().min(); a.set_ylim(lo - 0.05 * abs(lo), bl_.max().max() * 1.02)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "metrics_by_lighting.png")); plt.close()

    # noise vs sharpness trade-off
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    cluster = [m for m in ORDER if tab.loc[m, "Noise"] < 0.35]
    for a, ms, ttl in [(axs[0], ORDER, "All methods"), (axs[1], cluster, "Zoom: low-noise methods")]:
        for m in ms:
            x, y = tab.loc[m, "Noise"], tab.loc[m, "EdgeSSIM"]
            a.scatter(x, y, s=35, color="tab:gray" if m == "Blurred" else "tab:blue")
            a.annotate(m, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=8)
        a.set_xlabel("estimated noise sigma (lower = cleaner)"); a.set_ylabel("Edge-SSIM vs sharp (higher = better edges)")
        a.set_title(ttl); a.grid(alpha=.3)
    xs = tab.loc[cluster, "Noise"]; ys = tab.loc[cluster, "EdgeSSIM"]
    axs[1].set_xlim(xs.min() - 0.01, xs.max() + 0.03); axs[1].set_ylim(ys.min() - 0.0005, ys.max() + 0.0005)
    plt.suptitle("Edge preservation vs. noise amplification (test set means)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "edge_vs_noise.png")); plt.close()

    # histograms after enhancement for a low-light image
    if lows:
        name, bl, sh = lows[0]
        sel = ["Blurred", "HE", "CLAHE", "Gamma", "Retinex"]
        fig, ax = plt.subplots(2, 6, figsize=(13, 3.8))
        for j, m in enumerate(sel + ["Sharp"]):
            img = sh if m == "Sharp" else fns[m](bl)
            ax[0, j].imshow(img, cmap="gray", vmin=0, vmax=255); ax[0, j].axis("off"); ax[0, j].set_title(m, fontsize=8)
            ax[1, j].hist(img.ravel(), 64, range=(0, 255), color="tab:gray"); ax[1, j].set_yticks([])
        plt.suptitle(f"Low-light example {name}: image and histogram after each point operation", fontsize=9)
        plt.tight_layout(); plt.savefig(os.path.join(FIG, "lowlight_histograms.png")); plt.close()

    # why deconvolution fails: (a) strong Wiener = ringing, (b) the real blur kernel is not a straight line
    name, bl, sh = examples[1]
    fig, ax = plt.subplots(1, 5, figsize=(13, 2.3))
    shows = [("Blurred", bl), ("Wiener L=21 K=0.05", M.wiener_deconvolution(bl, 21, 0, 0.05)),
             ("Wiener L=31 K=0.3", M.wiener_deconvolution(bl, 31, 0, 0.3)),
             ("Wiener (tuned)", M.build_methods(p)["Wiener"](bl)), ("Sharp", sh)]
    for a, (t_, img) in zip(ax, shows):
        a.imshow(img, cmap="gray", vmin=0, vmax=255); a.axis("off")
        a.set_title(t_ if t_ == "Sharp" else f"{t_}\nPSNR {psnr(sh, img):.1f}  SSIM {ssim(sh, img):.2f}", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "wiener_ringing.png"), dpi=150); plt.close()

    fig, ax = plt.subplots(2, 5, figsize=(13, 3.6))
    for j, (name, bl, sh) in enumerate(test[:5]):
        B = np.fft.fft2(bl.astype(float) - bl.mean()); S = np.fft.fft2(sh.astype(float) - sh.mean())
        H = B * np.conj(S) / (np.abs(S) ** 2 + 1e3 * np.abs(S).mean())      # regularised B / S
        h = np.real(np.fft.fftshift(np.fft.ifft2(H))); c = np.array(h.shape) // 2
        ax[0, j].imshow(bl, cmap="gray", vmin=0, vmax=255); ax[0, j].set_title(name, fontsize=8)
        ax[1, j].imshow(np.clip(h[c[0] - 25:c[0] + 26, c[1] - 45:c[1] + 46], 0, None), cmap="hot")
        ax[0, j].axis("off"); ax[1, j].axis("off")
    ax[1, 0].set_title("estimated blur kernel", fontsize=8)
    plt.suptitle("Blur kernels estimated with the sharp reference (analysis only): long, uneven, multi-peak streaks", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "real_psf.png"), dpi=130); plt.close()

    # Wiener tuning surface
    log = pd.read_csv(os.path.join(OUT, "tuning_log.csv"))
    w = log[log.method == "Wiener"].pivot_table(index="wiener_len", columns="wiener_k", values="val_SSIM").round(4)
    w.index = w.index.astype(int); w = w.sort_index()
    fig, a = plt.subplots(figsize=(5, 3.5))
    im = a.imshow(w.values, cmap="viridis", aspect="auto"); plt.colorbar(im, label="val SSIM")
    a.set_xticks(range(len(w.columns))); a.set_xticklabels(w.columns); a.set_yticks(range(len(w.index))); a.set_yticklabels(w.index)
    a.set_xlabel("K (noise-to-signal ratio)"); a.set_ylabel("PSF length (px)"); a.set_title("Wiener tuning on validation set")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "wiener_tuning.png")); plt.close()


def figures_only(test):
    """Re-draw the figures from the saved CSVs without re-running tuning/evaluation."""
    with open(os.path.join(OUT, "params.json")) as f:
        p = json.load(f)
    p["clahe_tile"] = tuple(p["clahe_tile"])
    df = pd.read_csv(os.path.join(OUT, "test_per_image.csv"))
    tab = pd.read_csv(os.path.join(OUT, "table_overall.csv"), index_col=0)
    by_light = df.pivot_table(index="method", columns="lighting", values=["PSNR", "SSIM", "MSE", "EdgeSSIM"],
                              aggfunc="mean").reindex(ORDER)
    figures(test, p, df, tab, by_light)


if __name__ == "__main__":
    import sys
    t0 = time.time()
    val_pairs, test_pairs = data.make_split()
    val, test = load_set(val_pairs), load_set(test_pairs)
    if "--figures" in sys.argv:
        figures_only(test); print("figures redrawn"); sys.exit()
    print(f"validation = {len(val)}, test = {len(test)}")
    pd.DataFrame({"name": [n for n, *_ in val_pairs]}).to_csv(os.path.join(OUT, "split_validation.csv"), index=False)
    pd.DataFrame({"name": [n for n, *_ in test_pairs]}).to_csv(os.path.join(OUT, "split_test.csv"), index=False)
    print("== Task 1"); task1(val, test)
    print("== Tuning on validation"); params = tune(val)
    print("== Evaluation on test"); df, tab, by_light = evaluate(test, params)
    print("== Figures"); figures(test, params, df, tab, by_light)
    print(f"done in {time.time() - t0:.0f}s")
