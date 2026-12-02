"""Generate unified 3x2 Figure 6 from the 162-run vanilla SGD sweep
(DFA 13, 25, 49 x H = 8..128 x 6 independent-corpus seeds):
  Row 1 (A-B): Learning curves on DFA 49 at tight (H = 12) vs. ample (H = 128) capacity + exact DFA oracles
  Row 2 (C-D): Past-letter decay vs. H on DFA 49 (C); prev-word vs. same-word 2-back + DFA oracles across DFA 13/25/49 (D)
  Row 3 (E-F): Word-identity readout: full trajectory vs. single-step via-trie, direct, and via-DFA (E);
               full-trajectory word readout across DFA 13, 25, 49 vs. H + DFA trajectory oracles (F).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.dfa_vs_trie_cross.vocabs import VOCABS
from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
from scripts.h_sweep.run_multi_dfa_decay_sweep import BURN, N_STEPS, cv_cc_fast

DATA_DECAY = REPO / "experiments" / "sgd_multi_dfa_decay" / "multi_dfa_decay.json"
DATA_WORD = REPO / "experiments" / "sgd_multi_dfa_decay" / "word_vs_trie_readout.json"
DATA_TRAJ = REPO / "experiments" / "sgd_multi_dfa_decay" / "full_traj_word_readout.json"
DATA_WIN = REPO / "experiments" / "sgd_multi_dfa_decay" / "traj_window_word_readout.json"
OUT_3X2 = REPO / "paper" / "figures" / "compare" / "fig_multi_dfa_decay_3x2.jpg"

HS = (8, 12, 16, 24, 32, 48, 64, 96, 128)
SEEDS = (1, 2, 3, 4, 5, 6)
VNAMES = ("dfa13_trie60", "dfa25_trie60", "dfa49_trie60")
VSPECS = [
    ("dfa13_trie60", 13, "DFA 13", "#6baed6", "o"),
    ("dfa25_trie60", 25, "DFA 25", "#2171b5", "s"),
    ("dfa49_trie60", 49, "DFA 49", "#08306b", "D"),
]
KS = ("1", "2", "4")
K_COLORS = {"1": "#74c476", "2": "#2ca02c", "4": "#1f77b4"}
K_LABELS = {"1": "1 letter back", "2": "2 letters back", "4": "4 letters back"}
K_MARKERS = {"1": "o", "2": "s", "4": "^"}

COL_DFA, COL_TRIE, COL_CE = "#D62728", "#CC79A7", "#E66100"
STEPS = 16000


def compute_dfa_oracles() -> dict[str, dict]:
    out = {}
    for vname, _, _, _, _ in VSPECS:
        words = list(VOCABS[vname])
        lab, w_id, _, _, _, _ = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
        seq = lab["char"]
        T = np.arange(BURN, len(seq))
        q = np.array([str(v) for v in lab["dfa"][BURN:]])
        qs = sorted(set(q))
        X_dfa = np.eye(len(qs))[np.searchsorted(qs, q)]
        o = {"k": {}, "k_in": {}, "k_out": {}}
        for k in (1, 2, 4):
            y = np.array([seq[t - k] for t in T])
            m = (w_id[T] == w_id[T - k])
            o["k"][str(k)] = cv_cc_fast(X_dfa, y)
            o["k_in"][str(k)] = cv_cc_fast(X_dfa[m], y[m])
            o["k_out"][str(k)] = cv_cc_fast(X_dfa[~m], y[~m])
        out[vname] = o
    return out


def mean_se_rows(runs, fn):
    arr = np.array([[fn(q) for q in r["rows"]] for r in runs], dtype=float)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(arr.shape[0])


def plot_learning_panel(ax, runs, xs, ce_ylim, oracles_v, title, panel_lbl, *, show_ylabel=False, show_ce_label=False):
    for k in KS:
        ax.axhline(oracles_v["k"][k], color=K_COLORS[k], ls=(0, (3, 2.5)), lw=1.25, alpha=0.72, zorder=1)
    for k in KS:
        m, se = mean_se_rows(runs, lambda q, k=k: q["k"][k])
        ax.plot(xs, m, color=K_COLORS[k], lw=2.05, label=K_LABELS[k], zorder=3)
        ax.fill_between(xs, m - se, m + se, color=K_COLORS[k], alpha=0.14, lw=0, zorder=2)

    ax.plot(xs, mean_se_rows(runs, lambda q: q["dfa"])[0], color=COL_DFA, lw=2.5, zorder=4)
    ax.plot(xs, mean_se_rows(runs, lambda q: q["trie"])[0], color=COL_TRIE, lw=2.3, zorder=4)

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
    ax.set_xlim(0, STEPS); ax.set_ylim(-0.02, 1.04); ax.grid(True, alpha=0.20)
    ax.set_xlabel("training iteration")
    if show_ylabel:
        ax.set_ylabel("decoding / word accuracy")
    ax.set_title(title, fontsize=10.1, fontweight="bold")
    ax.text(-0.13, 1.06, panel_lbl, transform=ax.transAxes, fontsize=14.0, fontweight="bold")


def make_3x2() -> None:
    res = json.loads(DATA_DECAY.read_text(encoding="utf-8"))
    word_runs = [r for r in json.loads(DATA_WORD.read_text(encoding="utf-8")) if r["vname"] in VNAMES]
    traj_data = json.loads(DATA_TRAJ.read_text(encoding="utf-8"))
    traj_runs = traj_data["runs"]
    traj_oracles = traj_data["dfa_traj_oracles"]
    oracles = compute_dfa_oracles()

    xs = np.array([q["iter"] for q in res[0]["rows"]], dtype=float)
    hs_arr = np.array(HS, dtype=float)
    ce_all = [v for r in res if r["vname"] == "dfa49_trie60" and r["H"] in (12, 128)
              for v in r["val_ce"] if np.isfinite(v)]
    ce_ylim = (max(ce_all) + 0.12, max(0.0, min(ce_all) - 0.08))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2, "axes.spines.top": False})
    fig = plt.figure(figsize=(12.2, 11.8), facecolor="white")
    gs = gridspec.GridSpec(3, 2, left=0.075, right=0.925, top=0.925, bottom=0.055, wspace=0.28, hspace=0.38)

    # ==================== ROW 1 (A, B): Learning curves ====================
    r_49_tight = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == 12]
    r_49_wide = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == 128]
    plot_learning_panel(fig.add_subplot(gs[0, 0]), r_49_tight, xs, ce_ylim, oracles["dfa49_trie60"],
                        "DFA 49 — Tight capacity (H = 12)", "A", show_ylabel=True)
    plot_learning_panel(fig.add_subplot(gs[0, 1]), r_49_wide, xs, ce_ylim, oracles["dfa49_trie60"],
                        "DFA 49 — Ample capacity (H = 128)", "B", show_ce_label=True)

    top_handles = [
        Line2D([0], [0], color=COL_DFA, lw=2.5, label="DFA state"),
        Line2D([0], [0], color=COL_TRIE, lw=2.3, label="trie state"),
        Line2D([0], [0], color=K_COLORS["1"], lw=2.1, label="1 back"),
        Line2D([0], [0], color=K_COLORS["2"], lw=2.1, label="2 back"),
        Line2D([0], [0], color=K_COLORS["4"], lw=2.1, label="4 back"),
        Line2D([0], [0], color="#555", ls=(0, (3, 2.5)), lw=1.35, label="DFA oracle"),
        Line2D([0], [0], color="black", ls="--", lw=1.5, label="word acc."),
        Line2D([0], [0], color=COL_CE, ls=":", lw=2.1, label="val CE (inv.)"),
    ]
    fig.legend(handles=top_handles, loc="upper center", ncol=8, fontsize=8.1,
               frameon=True, facecolor="white", edgecolor="#DDD", bbox_to_anchor=(0.50, 0.988),
               columnspacing=1.1, handlelength=2.0)

    # ==================== ROW 2 (C, D): Decay & Boundary Reset ====================
    ax = fig.add_subplot(gs[1, 0])
    ax.spines["right"].set_visible(False)
    for k in KS:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == H]
            drops = [max(0.0, max(q["k"][k] for q in r["rows"]) - r["rows"][-1]["k"][k]) for r in rr]
            means.append(np.mean(drops)); ses.append(np.std(drops) / np.sqrt(len(drops)))
        ax.errorbar(hs_arr, means, yerr=ses, color=K_COLORS[k], marker=K_MARKERS[k],
                    ms=5.8, lw=2.2, capsize=2.8, label=f"{k} back")
    ax.axvline(49, color=COL_DFA, ls=":", lw=1.4, alpha=0.8)
    ax.text(45.5, 0.22, "DFA = 49", color=COL_DFA, fontsize=8.5, fontweight="bold", ha="right")
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(-0.01, 0.25); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("post-peak memory decay\n(peak − final accuracy)")
    ax.set_title("DFA 49: Past-letter decay vanishes above H = 49", fontsize=10.1, fontweight="bold")
    ax.legend(fontsize=8.3, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper right")
    ax.text(-0.13, 1.06, "C", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    ax = fig.add_subplot(gs[1, 1])
    ax.spines["right"].set_visible(False)
    for vname, _, _, col, _ in VSPECS:
        ax.axhline(oracles[vname]["k_out"]["2"], color=col, ls=(0, (3, 2.5)), lw=1.25, alpha=0.65, zorder=1)
    ax.axhline(oracles["dfa49_trie60"]["k_in"]["2"], color="#2ca02c", ls=(0, (3, 2.5)), lw=1.35, alpha=0.72, zorder=1)
    for vname, _, lbl, col, mk in VSPECS:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["vname"] == vname and r["H"] == H]
            vals = [r["rows"][-1]["k_out"]["2"] for r in rr]
            means.append(np.mean(vals)); ses.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(hs_arr, means, yerr=ses, color=col, marker=mk, ms=5.8, lw=2.2, capsize=2.8,
                    label=f"prev word ({lbl})", zorder=3)
    m_in, se_in = [], []
    for H in HS:
        rr = [r for r in res if r["vname"] == "dfa49_trie60" and r["H"] == H]
        vals = [r["rows"][-1]["k_in"]["2"] for r in rr]
        m_in.append(np.mean(vals)); se_in.append(np.std(vals) / np.sqrt(len(vals)))
    ax.errorbar(hs_arr, m_in, yerr=se_in, color="#2ca02c", ls="-", marker="^", ms=5.8, lw=2.1, capsize=2.8,
                label="same word (DFA 49)", zorder=3)
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(0.0, 1.05); ax.grid(True, alpha=0.20)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("final 2-back decoding accuracy")
    ax.set_title("Tight capacity collapses to the DFA oracle", fontsize=10.1, fontweight="bold")
    h_d, l_d = ax.get_legend_handles_labels()
    h_d.append(Line2D([0], [0], color="#555", ls=(0, (3, 2.5)), lw=1.35)); l_d.append("DFA oracle")
    ax.legend(h_d, l_d, fontsize=7.9, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")
    ax.text(-0.13, 1.06, "D", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # ==================== ROW 3 (E, F): Word-identity readout (Single-step vs. Full trajectory) ====================
    # Panel E: Mean across DFA 13, 25, 49: Full-trajectory vs single-step (via trie, direct, via DFA)
    ax = fig.add_subplot(gs[2, 0])
    ax.spines["right"].set_visible(False)

    def seed_mean_se(run_list, key):
        means, ses = [], []
        for H in HS:
            ps = [np.mean([r[key] for r in run_list if r["H"] == H and r["seed"] == s]) for s in SEEDS]
            means.append(np.mean(ps)); ses.append(np.std(ps) / np.sqrt(len(ps)))
        return np.array(means), np.array(ses)

    m_traj, se_traj = seed_mean_se(traj_runs, "traj_concat")
    m_tri, se_tri = seed_mean_se(word_runs, "trie_all")
    m_dir, se_dir = seed_mean_se(word_runs, "direct_all")
    m_dfa, se_dfa = seed_mean_se(word_runs, "dfa_all")

    ax.errorbar(hs_arr, m_traj, yerr=se_traj, color="#111111", ls="-", marker="D", ms=5.6, lw=2.3, capsize=2.8,
                label="full trajectory [h₁…h₅]", zorder=5)
    ax.errorbar(hs_arr, m_tri, yerr=se_tri, color=COL_TRIE, ls="--", marker="s", ms=5.8, lw=2.3, capsize=2.8,
                label="single step via trie", zorder=4)
    ax.errorbar(hs_arr, m_dir, yerr=se_dir, color="#2171b5", ls="-", marker="o", ms=6.0, lw=2.4, capsize=2.8,
                label="single step direct", zorder=5)
    ax.errorbar(hs_arr, m_dfa, yerr=se_dfa, color=COL_DFA, ls=":", marker="+", ms=7.0, lw=2.3, capsize=2.4,
                label="single step via DFA", zorder=3)
    ax.fill_between(hs_arr, m_dir, m_tri, color=COL_TRIE, alpha=0.12, lw=0)

    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(0.25, 1.05); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("word-identity decoding\n(chance-corrected)")
    ax.set_title("Words live as trajectories, not single-step clusters", fontsize=10.1, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")
    ax.text(-0.13, 1.06, "E", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # Panel F: Trajectory steps needed from word end for 90% word decoding across DFA 13, 25, 49 vs H
    ax = fig.add_subplot(gs[2, 1])
    ax.spines["right"].set_visible(False)
    win_runs = [r for r in json.loads(DATA_WIN.read_text(encoding="utf-8")) if r["vname"] in VNAMES]
    ms5 = np.arange(1, 6)

    def steps_needed(accs, thresh=0.90):
        if accs[0] >= thresh:
            return 1.0
        for i in range(1, len(ms5)):
            if accs[i] >= thresh:
                frac = (thresh - accs[i - 1]) / max(accs[i] - accs[i - 1], 1e-9)
                return float(ms5[i - 1] + frac)
        return 5.5

    for vname, _, lbl, col, mk in VSPECS:
        means, ses = [], []
        for H in HS:
            rr = [r for r in win_runs if r["vname"] == vname and r["H"] == H]
            vals = [steps_needed(np.array([r["by_m"][str(m)] for m in ms5])) for r in rr]
            means.append(np.mean(vals)); ses.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(hs_arr, means, yerr=ses, color=col, marker=mk, ms=6.0, lw=2.3, capsize=2.8,
                    label=lbl, zorder=3)

    ax.axhline(5.0, color="#888", ls="--", lw=1.0, alpha=0.6)
    ax.text(8.5, 5.10, "full 5-letter word", fontsize=8.0, color="#666")
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(0.7, 5.8); ax.set_yticks([1, 2, 3, 4, 5, 5.5]); ax.set_yticklabels(["1", "2", "3", "4", "5", ">5"])
    ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("trajectory steps needed\nfor 90% word decoding")
    ax.set_title("Steps of trajectory needed to decode word", fontsize=10.1, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True, facecolor="white", edgecolor="#DDD",
              loc="lower left", bbox_to_anchor=(0.02, 0.22))
    ax.text(-0.13, 1.06, "F", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    fig.savefig(OUT_3X2, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_3X2)


if __name__ == "__main__":
    make_3x2()
