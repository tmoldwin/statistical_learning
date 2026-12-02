"""Generate clean, comprehensive multi-DFA Figure 6 from the 162-run vanilla SGD sweep
(DFA 13, 25, 49 x H = 8..128 x 6 independent-corpus seeds).

Uses a consistent, minimal set of 3 lookback curves (1, 2, 4 letters back) across
the learning-curve panels so there is no rainbow clutter or panel mismatch.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "experiments" / "sgd_multi_dfa_decay" / "multi_dfa_decay.json"
OUT_2X3 = REPO / "paper" / "figures" / "compare" / "fig_multi_dfa_decay_2x3.jpg"
OUT_2X2 = REPO / "paper" / "figures" / "compare" / "fig_multi_dfa_decay_2x2.jpg"

HS = (8, 12, 16, 24, 32, 48, 64, 96, 128)
VSPECS = [
    ("dfa13_trie60", 13, "DFA 13", "#6baed6", "o"),
    ("dfa25_trie60", 25, "DFA 25", "#2171b5", "s"),
    ("dfa49_trie60", 49, "DFA 49", "#08306b", "D"),
]
KS = ("1", "2", "4")
K_COLORS = {"1": "#74c476", "2": "#2ca02c", "4": "#1f77b4"}
K_LABELS = {"1": "1 back", "2": "2 back", "4": "4 back"}
K_MARKERS = {"1": "o", "2": "s", "4": "^"}

COL_DFA, COL_TRIE, COL_CE = "#D62728", "#CC79A7", "#E66100"
STEPS = 16000


def mean_se_rows(runs, fn):
    arr = np.array([[fn(q) for q in r["rows"]] for r in runs], dtype=float)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(arr.shape[0])


def plot_learning_panel(ax, runs, xs, ce_ylim, title, panel_lbl, *, show_ylabel=False, show_ce_label=False):
    for k in KS:
        m, se = mean_se_rows(runs, lambda q, k=k: q["k"][k])
        ax.plot(xs, m, color=K_COLORS[k], lw=2.0, label=K_LABELS[k], zorder=3)
        ax.fill_between(xs, m - se, m + se, color=K_COLORS[k], alpha=0.14, lw=0, zorder=2)

    m_dfa, _ = mean_se_rows(runs, lambda q: q["dfa"])
    m_tri, _ = mean_se_rows(runs, lambda q: q["trie"])
    ax.plot(xs, m_dfa, color=COL_DFA, lw=2.5, zorder=4)
    ax.plot(xs, m_tri, color=COL_TRIE, lw=2.3, zorder=4)

    m_it = np.array(runs[0]["metric_iters"], dtype=float)
    ax.plot(m_it, np.nanmean([r["word_acc"] for r in runs], axis=0), color="black", ls="--", lw=1.5, zorder=5)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(m_it, np.nanmean([r["val_ce"] for r in runs], axis=0), color=COL_CE, ls=":", lw=2.1, alpha=0.92, zorder=5)
    ax2.set_ylim(ce_ylim)
    if show_ce_label:
        ax2.set_ylabel("val CE / char (inverted)", color=COL_CE, fontsize=9.0)
        ax2.tick_params(axis="y", colors=COL_CE, labelsize=8.3)
    else:
        ax2.set_yticklabels([])
        ax2.tick_params(axis="y", length=0)
        ax2.spines["right"].set_visible(False)

    ax.set_xscale("symlog", linthresh=10)
    ax.set_xticks([0, 10, 100, 1000, 10000])
    ax.set_xticklabels(["0", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    ax.set_xlim(0, STEPS); ax.set_ylim(-0.02, 1.04); ax.grid(True, alpha=0.22)
    ax.set_xlabel("training iteration")
    if show_ylabel:
        ax.set_ylabel("decoding / word accuracy")
    ax.set_title(title, fontsize=10.1, fontweight="bold")
    ax.text(-0.14, 1.06, panel_lbl, transform=ax.transAxes, fontsize=14.0, fontweight="bold")


def make_2x3(res: list[dict]) -> None:
    xs = np.array([q["iter"] for q in res[0]["rows"]], dtype=float)
    hs_arr = np.array(HS, dtype=float)
    ce_all = [v for r in res if r["vname"] in ("dfa25_trie60", "dfa49_trie60") and r["H"] in (12, 16, 128)
              for v in r["val_ce"] if np.isfinite(v)]
    ce_ylim = (max(ce_all) + 0.12, max(0.0, min(ce_all) - 0.08))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.1, "axes.spines.top": False})
    fig = plt.figure(figsize=(14.4, 8.3), facecolor="white")
    gs = gridspec.GridSpec(2, 3, left=0.058, right=0.945, top=0.90, bottom=0.085, wspace=0.28, hspace=0.38)

    # Row 1: Learning dynamics (consistent 1, 2, 4 back)
    r_25_tight = [r for r in res if r["vname"] == "dfa25_trie60" and r["H"] == 12]
    r_49_tight = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == 16]
    r_49_wide = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == 128]

    plot_learning_panel(fig.add_subplot(gs[0, 0]), r_25_tight, xs, ce_ylim,
                        "DFA 25 — Tight (H = 12)", "A", show_ylabel=True)
    plot_learning_panel(fig.add_subplot(gs[0, 1]), r_49_tight, xs, ce_ylim,
                        "DFA 49 — Tight (H = 16)", "B")
    plot_learning_panel(fig.add_subplot(gs[0, 2]), r_49_wide, xs, ce_ylim,
                        "DFA 49 — Ample (H = 128)", "C", show_ce_label=True)

    # Shared clean top-row legend
    top_handles = [
        Line2D([0], [0], color=COL_DFA, lw=2.5, label="DFA state"),
        Line2D([0], [0], color=COL_TRIE, lw=2.3, label="trie state"),
        Line2D([0], [0], color=K_COLORS["1"], lw=2.1, label="1 letter back"),
        Line2D([0], [0], color=K_COLORS["2"], lw=2.1, label="2 letters back"),
        Line2D([0], [0], color=K_COLORS["4"], lw=2.1, label="4 letters back"),
        Line2D([0], [0], color="black", ls="--", lw=1.5, label="word acc."),
        Line2D([0], [0], color=COL_CE, ls=":", lw=2.1, label="val CE (inv.)"),
    ]
    fig.legend(handles=top_handles, loc="upper center", ncol=7, fontsize=8.5,
               frameon=True, facecolor="white", edgecolor="#DDD", bbox_to_anchor=(0.50, 0.985))

    # Panel D: Post-peak decay vs H for the EXACT same 3 lookbacks (1, 2, 4 back) on DFA 49
    ax = fig.add_subplot(gs[1, 0])
    ax.spines["right"].set_visible(False)
    for k in KS:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == H]
            drops = [max(0.0, max(q["k"][k] for q in r["rows"]) - r["rows"][-1]["k"][k]) for r in rr]
            means.append(np.mean(drops)); ses.append(np.std(drops) / np.sqrt(len(drops)))
        ax.errorbar(hs_arr, means, yerr=ses, color=K_COLORS[k], marker=K_MARKERS[k],
                    ms=5.8, lw=2.1, capsize=2.8, label=f"{k} back")
    ax.axvline(49, color=COL_DFA, ls=":", lw=1.4, alpha=0.8)
    ax.text(46, 0.225, "DFA = 49", color=COL_DFA, fontsize=8.3, fontweight="bold", ha="right")
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS], fontsize=8.0)
    ax.set_ylim(-0.01, 0.25); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H")
    ax.set_ylabel("post-peak decay\n(peak − final accuracy)")
    ax.set_title("DFA 49: Decay drops to ~0 above H = 49", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper right")
    ax.text(-0.14, 1.06, "D", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # Panel E: Previous-word retention (final 2-back prev word) vs H across ALL 3 DFA sizes!
    ax = fig.add_subplot(gs[1, 1])
    ax.spines["right"].set_visible(False)
    for vname, d_st, lbl, col, mk in VSPECS:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["vname"] == vname and r["H"] == H]
            vals = [r["rows"][-1]["k_out"]["2"] for r in rr]
            means.append(np.mean(vals)); ses.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(hs_arr, means, yerr=ses, color=col, marker=mk, ms=5.8, lw=2.2, capsize=2.8, label=lbl)
    # Reference: DFA 49 same-word 2-back (stays high)
    m_in, se_in = [], []
    for H in HS:
        rr = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == H]
        vals = [r["rows"][-1]["k_in"]["2"] for r in rr]
        m_in.append(np.mean(vals)); se_in.append(np.std(vals) / np.sqrt(len(vals)))
    ax.errorbar(hs_arr, m_in, yerr=se_in, color="#2ca02c", ls="--", marker="^", ms=5.2, lw=1.9, capsize=2.5,
                label="same word (DFA 49)")
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS], fontsize=8.0)
    ax.set_ylim(0.0, 1.05); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H")
    ax.set_ylabel("final 2-back accuracy")
    ax.set_title("Previous-word erasure shifts with DFA size", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")
    ax.text(-0.14, 1.06, "E", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # Panel F: Post-peak previous-word decay (2-back prev word) vs H across ALL 3 DFA sizes!
    ax = fig.add_subplot(gs[1, 2])
    ax.spines["right"].set_visible(False)
    for vname, d_st, lbl, col, mk in VSPECS:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["vname"] == vname and r["H"] == H]
            drops = [max(0.0, max(q["k_out"]["2"] for q in r["rows"]) - r["rows"][-1]["k_out"]["2"]) for r in rr]
            means.append(np.mean(drops)); ses.append(np.std(drops) / np.sqrt(len(drops)))
        ax.errorbar(hs_arr, means, yerr=ses, color=col, marker=mk, ms=5.8, lw=2.2, capsize=2.8, label=lbl)
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS], fontsize=8.0)
    ax.set_ylim(-0.02, 0.70); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H")
    ax.set_ylabel("previous-word 2-back decay\n(peak − final)")
    ax.set_title("Cross-boundary forgetting across DFA sizes", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper right")
    ax.text(-0.14, 1.06, "F", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    fig.savefig(OUT_2X3, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_2X3)


def make_2x2(res: list[dict]) -> None:
    """Alternative super-tight 2x2:
      A: DFA 49 Tight (H = 16)   [1, 2, 4 back + DFA, trie, word acc, val CE inv]
      B: DFA 49 Ample (H = 128)  [exact same lines]
      C: Mean past-letter decay (1, 2, 4 back) vs H across DFA 13, 25, 49 — OR 1, 2, 4 back on DFA 49
      D: Previous-word vs same-word 2-back retention vs H across DFA 13, 25, 49
    """
    xs = np.array([q["iter"] for q in res[0]["rows"]], dtype=float)
    hs_arr = np.array(HS, dtype=float)
    ce_all = [v for r in res if r["vname"] == "dfa49_trie60" and r["H"] in (16, 128)
              for v in r["val_ce"] if np.isfinite(v)]
    ce_ylim = (max(ce_all) + 0.12, max(0.0, min(ce_all) - 0.08))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "axes.spines.top": False})
    fig = plt.figure(figsize=(12.0, 8.2), facecolor="white")
    gs = gridspec.GridSpec(2, 2, left=0.075, right=0.925, top=0.895, bottom=0.085, wspace=0.28, hspace=0.38)

    r_49_tight = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == 16]
    r_49_wide = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == 128]

    plot_learning_panel(fig.add_subplot(gs[0, 0]), r_49_tight, xs, ce_ylim,
                        "DFA 49 — Tight capacity (H = 16)", "A", show_ylabel=True)
    plot_learning_panel(fig.add_subplot(gs[0, 1]), r_49_wide, xs, ce_ylim,
                        "DFA 49 — Ample capacity (H = 128)", "B", show_ce_label=True)

    top_handles = [
        Line2D([0], [0], color=COL_DFA, lw=2.5, label="DFA state"),
        Line2D([0], [0], color=COL_TRIE, lw=2.3, label="trie state"),
        Line2D([0], [0], color=K_COLORS["1"], lw=2.1, label="1 letter back"),
        Line2D([0], [0], color=K_COLORS["2"], lw=2.1, label="2 letters back"),
        Line2D([0], [0], color=K_COLORS["4"], lw=2.1, label="4 letters back"),
        Line2D([0], [0], color="black", ls="--", lw=1.5, label="word acc."),
        Line2D([0], [0], color=COL_CE, ls=":", lw=2.1, label="val CE (inv.)"),
    ]
    fig.legend(handles=top_handles, loc="upper center", ncol=7, fontsize=8.4,
               frameon=True, facecolor="white", edgecolor="#DDD", bbox_to_anchor=(0.50, 0.985))

    # Panel C: Decay (peak - final) of 1, 2, 4 back on DFA 49 (matches A-B colors 1-to-1!)
    ax = fig.add_subplot(gs[1, 0])
    ax.spines["right"].set_visible(False)
    for k in KS:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == H]
            drops = [max(0.0, max(q["k"][k] for q in r["rows"]) - r["rows"][-1]["k"][k]) for r in rr]
            means.append(np.mean(drops)); ses.append(np.std(drops) / np.sqrt(len(drops)))
        ax.errorbar(hs_arr, means, yerr=ses, color=K_COLORS[k], marker=K_MARKERS[k],
                    ms=6.0, lw=2.2, capsize=3.0, label=f"{k} back")
    ax.axvline(49, color=COL_DFA, ls=":", lw=1.4, alpha=0.8)
    ax.text(45.5, 0.22, "DFA = 49", color=COL_DFA, fontsize=8.6, fontweight="bold", ha="right")
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(-0.01, 0.25); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("post-peak memory decay\n(peak − final accuracy)")
    ax.set_title("DFA 49: Past-letter decay vanishes above H = 49", fontsize=10.1, fontweight="bold")
    ax.legend(fontsize=8.4, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper right")
    ax.text(-0.13, 1.06, "C", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # Panel D: Across ALL 3 languages (DFA 13, 25, 49): final previous-word 2-back vs H (+ DFA 49 same-word ref)
    ax = fig.add_subplot(gs[1, 1])
    ax.spines["right"].set_visible(False)
    for vname, d_st, lbl, col, mk in VSPECS:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["vname"] == vname and r["H"] == H]
            vals = [r["rows"][-1]["k_out"]["2"] for r in rr]
            means.append(np.mean(vals)); ses.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(hs_arr, means, yerr=ses, color=col, marker=mk, ms=6.0, lw=2.3, capsize=3.0,
                    label=f"prev word ({lbl})")
    m_in, se_in = [], []
    for H in HS:
        rr = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == H]
        vals = [r["rows"][-1]["k_in"]["2"] for r in rr]
        m_in.append(np.mean(vals)); se_in.append(np.std(vals) / np.sqrt(len(vals)))
    ax.errorbar(hs_arr, m_in, yerr=se_in, color="#2ca02c", ls="--", marker="^", ms=5.5, lw=2.0, capsize=2.8,
                label="same word (DFA 49)")
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(0.0, 1.05); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("final 2-back decoding accuracy")
    ax.set_title("Previous-word erasure shifts with DFA size", fontsize=10.1, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")
    ax.text(-0.13, 1.06, "D", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    fig.savefig(OUT_2X2, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_2X2)


if __name__ == "__main__":
    res = json.loads(DATA.read_text(encoding="utf-8"))
    make_2x3(res)
    make_2x2(res)
