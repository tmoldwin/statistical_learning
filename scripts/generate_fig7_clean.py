"""Generate clean, human-friendly 2x2 Figure 7: Col 1 = H = 16 (tight capacity), Col 2 = H = 100 (ample capacity).

Row 1 (A, B): Letter lookbacks (0..8 steps back), minimal DFA, trie, and word accuracy over training
              on the 8-word mixed English vocabulary (DFA 22, mean across 3 seeds).
Row 2 (C, D): Within-word decoding across the 6-letter shared middle '-pressi-' in eng_ight_press
              (DFA track vs. merged prefix within track vs. previous word; mean +/- min-max across 3/3 solved seeds).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "paper" / "figures" / "compare" / "fig07_memory_and_decay.jpg"

KMAX = 8
K_CMAP = plt.get_cmap("viridis_r", KMAX + 1)
COL_DFA, COL_TRIE, COL_HIST = "#D62728", "#CC79A7", "#1F77B4"
FAM = "-pressi- family (10 letters)"
MIDDLE = "pressi"


def mean_curve(runs, x_fn, y_fn, grid):
    curves = [np.interp(grid, x_fn(r), y_fn(r), right=y_fn(r)[-1]) for r in runs if len(x_fn(r)) >= 2]
    return np.nanmean(curves, axis=0) if curves else None


def main() -> None:
    lc = json.loads((REPO / "experiments/h_sweep_snap_ns/learning_curves.json").read_text(encoding="utf-8"))
    eng = json.loads((REPO / "experiments/eng_long_memory_snap_ns/analysis.json").read_text(encoding="utf-8"))

    # Best illustrative vocab for letter lookbacks: rid=15 (8 words, DFA 22; solved at both H=16 and H=100)
    runs_r15 = [d for d in lc if d["rid"] == 15]
    tmax = max(max(r["metric_iters"]) for r in runs_r15 if r["H"] in (16, 100))
    grid = np.unique(np.concatenate([[0.0], np.geomspace(1, tmax, 150)]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.4,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(11.8, 8.6), facecolor="white")
    gs = gridspec.GridSpec(2, 2, left=0.08, right=0.89, top=0.93, bottom=0.09, wspace=0.26, hspace=0.38)

    # ---- Row 1 (A, B): Letter lookbacks over training (8 words, DFA 22) ----
    for col, (lbl, H) in enumerate([("A", 16), ("B", 100)]):
        ax = fig.add_subplot(gs[0, col])
        rr = [r for r in runs_r15 if r["H"] == H]
        ck_x = lambda r: np.array([q["iter"] for q in r["ckpts"]], float)
        for k in range(0, KMAX + 1):
            key = (lambda q: q["cur"]) if k == 0 else (lambda q, k=k: q["back"][k - 1])
            m = mean_curve(rr, ck_x, lambda r, key=key: np.array([key(q) for q in r["ckpts"]], float), grid)
            if m is not None:
                ax.plot(grid, m, color=K_CMAP((k + 0.5) / (KMAX + 1)), lw=1.4)
        for f, c in (("dfa", COL_DFA), ("prefix", COL_TRIE)):
            m = mean_curve(rr, ck_x, lambda r, f=f: np.array([q[f] for q in r["ckpts"]], float), grid)
            ax.plot(grid, m, color=c, lw=2.5, alpha=0.95)
        mw = mean_curve(rr, lambda r: np.array(r["metric_iters"], float), lambda r: np.array(r["word_acc"], float), grid)
        ax.plot(grid, mw, color="black", ls="--", lw=1.4)

        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([0, 10, 100, 1000, 10000])
        ax.set_xticklabels(["0", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
        ax.set_xlim(0, tmax); ax.set_ylim(-0.02, 1.04); ax.grid(True, alpha=0.22)
        ax.set_xlabel("training iteration")
        if col == 0:
            ax.set_ylabel("decoding / word accuracy")
        ax.set_title(f"Letter lookbacks over training (8 words, H = {H})", fontsize=9.8, fontweight="bold")
        ax.text(-0.14, 1.07, lbl, transform=ax.transAxes, fontsize=14.5, fontweight="bold")

    # Colorbar + legend for Row 1 in right gutter
    cax = fig.add_axes([0.908, 0.655, 0.014, 0.265])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(-0.5, KMAX + 0.5), cmap=K_CMAP), cax=cax, ticks=range(0, KMAX + 1))
    cb.set_label("letters back\n(0 = current)", fontsize=8.8)
    cb.ax.tick_params(labelsize=8.2)
    fig.legend(handles=[
        Line2D([0], [0], color=COL_DFA, lw=2.5, label="DFA state"),
        Line2D([0], [0], color=COL_TRIE, lw=2.5, label="trie state"),
        Line2D([0], [0], color="black", ls="--", lw=1.4, label="word acc."),
    ], loc="upper left", bbox_to_anchor=(0.898, 0.625), frameon=False, fontsize=8.4)

    # ---- Row 2 (C, D): Within-word decay across -pressi- ----
    xlabels = ["pre"] + list(MIDDLE) + ["suf"]
    x = np.arange(len(xlabels))
    for col, (lbl, H) in enumerate([("C", 16), ("D", 100)]):
        ax = fig.add_subplot(gs[1, col])
        sub = [d for d in eng if d["H"] == H and d["word_acc"] >= 0.90]
        for key, c, mk, lw in (("dfa_track", COL_DFA, "o", 2.4), ("merged_prefix", COL_TRIE, "s", 2.2), ("prev_history", COL_HIST, "^", 1.8)):
            arr = np.array([d["final_prof"][FAM][key] for d in sub], float)
            m = np.nanmean(arr, axis=0)
            ax.plot(x, m, color=c, lw=lw, marker=mk, ms=4.8)
            ax.fill_between(x, np.nanmin(arr, axis=0), np.nanmax(arr, axis=0), color=c, alpha=0.14, lw=0)
        ax.axhline(0, color="#888888", lw=0.7, ls=":")
        ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=9.0)
        ax.set_ylim(-0.05, 1.06); ax.grid(True, alpha=0.22)
        ax.set_xlabel("letter position in -pressi- words")
        if col == 0:
            ax.set_ylabel("decoding (0 = chance, 1 = perfect)")
            ax.legend(handles=[
                Line2D([0], [0], color=COL_DFA, lw=2.4, marker="o", ms=5, label="DFA track (needed for suffix)"),
                Line2D([0], [0], color=COL_TRIE, lw=2.2, marker="s", ms=5, label="merged prefix (trie-only)"),
                Line2D([0], [0], color=COL_HIST, lw=1.8, marker="^", ms=5, label="previous word (past history)"),
            ], loc="center left", bbox_to_anchor=(0.01, 0.42), frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)
        ax.set_title(f"Within-word decay across -pressi- (H = {H})", fontsize=9.8, fontweight="bold")
        ax.text(-0.14, 1.07, lbl, transform=ax.transAxes, fontsize=14.5, fontweight="bold")

    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
