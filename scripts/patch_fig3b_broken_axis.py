"""Patch Figure 3B (center: top-k PCA; right: random neurons) to use a clean broken x-axis (1..20 // 50 star)
matching Figure 6A, with all 5 full-H=50 stars vertically aligned at x=50 instead of staggered horizontally.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

REPO = Path(r"c:\Code\statistical_learning")
SRC_IMG = REPO / "paper" / "figures" / "demo" / "fig03_pca_and_decoding_v3.jpg"
OUT_IMG = REPO / "paper" / "figures" / "demo" / "fig03_pca_and_decoding_v4.jpg"
DEC_JSON = REPO / "experiments" / "eight_word_ate_at_demo_ns" / "rnn" / "plots" / "decoding" / "decoding_with_word_seed_mean.json"

FEATURES = ("char", "dfa", "position", "position_from_end", "word")
FEATURE_COLORS = {
    "char": "#E69F00",
    "dfa": "#0072B2",
    "position": "#009E73",
    "position_from_end": "#CC79A7",
    "word": "#D55E00",
}


def chance_corr(acc: float, chance: float) -> float:
    if not np.isfinite(acc) or not np.isfinite(chance) or chance >= 0.9999:
        return np.nan
    return (acc - chance) / (1.0 - chance)


def main():
    d = json.loads(DEC_JSON.read_text(encoding="utf-8"))
    seed_panels = list(d["panels"].values())

    base = Image.open(SRC_IMG).convert("RGB")
    W, H = base.size
    print(f"Base Fig 3 size: {W} x {H}")

    # In fig03_pca_and_decoding_v3.jpg (1860 x 1707), Row B sits below the legend (~y=1185..1700),
    # with the bar plot on the left (x=0..615) and the two decoding panels on x=625..1855.
    x0, x1 = 625, 1852
    y0, y1 = 1185, 1695
    pw, ph = x1 - x0, y1 - y0
    dpi = 200

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.4,
    })

    fig = plt.figure(figsize=(pw / dpi, ph / dpi), dpi=dpi, facecolor="white")
    gs = gridspec.GridSpec(1, 2, left=0.095, right=0.965, top=0.875, bottom=0.205, wspace=0.28)

    ks = np.arange(1, 21)
    x_full = 23.8

    for col, (field, full_field, title, xlabel) in enumerate([
        ("by_k", "full_hidden", "top-k PCA", "# PCs  |  ★ = full (50)"),
        ("by_k_neurons", "full_hidden_neurons", "random neurons", "# neurons  |  ★ = full (50)  |  30 draws/seed"),
    ]):
        ax = fig.add_subplot(gs[0, col])

        # Draw DFA-state oracles (mean across 6 seeds)
        for f in FEATURES:
            if f == "dfa":
                continue
            ocs = [float(p["features"][f]["dfa_oracle_cc"]) for p in seed_panels if f in p["features"]]
            if ocs:
                ax.axhline(float(np.mean(ocs)), color=FEATURE_COLORS[f], ls="--", lw=1.1, alpha=0.75, zorder=2)

        for f in FEATURES:
            col_c = FEATURE_COLORS[f]
            curves, fulls = [], []
            for p in seed_panels:
                fd = p["features"][f]
                ch = float(fd["null_chance"])
                raw = np.asarray(fd[field], dtype=float)[:20]
                curves.append(np.array([chance_corr(v, ch) for v in raw], dtype=float))
                fulls.append(chance_corr(float(fd[full_field]), ch))
            arr = np.asarray(curves, dtype=float)
            ym, ys = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
            ax.fill_between(ks, np.clip(ym - ys, -0.02, 1.02), np.clip(ym + ys, -0.02, 1.02),
                            color=col_c, alpha=0.18, zorder=3)
            ax.plot(ks, ym, color=col_c, lw=2.2, zorder=4)

            fm, fs = float(np.mean(fulls)), float(np.std(fulls))
            ax.plot([20, x_full], [ym[-1], fm], color=col_c, ls=":", lw=1.05, alpha=0.60, zorder=3)
            ax.errorbar(
                [x_full], [fm], yerr=[fs],
                fmt="*", markersize=9.5, color=col_c, ecolor=col_c,
                elinewidth=1.2, capsize=2.4, markeredgecolor="white", markeredgewidth=0.4,
                zorder=6,
            )

        # Clean vertical axis-break cue between 20 and 50
        ax.axvline(21.9, color="#DDDDDD", ls="-", lw=3.8, zorder=1)
        ax.text(21.9, -0.04, "//", ha="center", va="center", fontsize=8.0,
                fontweight="bold", color="#555555", clip_on=False, zorder=8)

        ax.set_title(title, pad=7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("(accuracy − chance) / (1 − chance)")
        ax.set_xlim(1, 25.3)
        ax.set_xticks([1, 5, 10, 15, 20, x_full])
        ax.set_xticklabels(["1", "5", "10", "15", "20", "50"])
        ax.set_ylim(-0.04, 1.06)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.22)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    patch_img = Image.open(buf).convert("RGB").resize((pw, ph), Image.LANCZOS)

    out = base.copy()
    out.paste(patch_img, (x0, y0))
    out.save(OUT_IMG, quality=95)
    print(f"Saved {OUT_IMG} ({OUT_IMG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
