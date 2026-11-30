"""Generate Figure 6 v2: 2x4 side-by-side multiplexed decoding with word entropy over learning.

Left 2x2 (A): Final chance-corrected decoding vs top-k PCs (top) and random k neurons (bottom)
              for DFA 4-29 (n=25) and DFA 29-49 (n=25), with dashed DFA-state oracles.
Right 2x2 (B): Early learning progress (0.00-0.21) using 3 PCs (top) and 15 PCs (bottom),
               with BOTH word error (dashed grey) and normalized word entropy H / log2 |V|
               (dotted black + subtle band) on the right 0.0-1.0 axis.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(r"c:\Code\statistical_learning")
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
CKPT_DIR = SCRATCH / "checkpoints"
OUT_PATH = REPO / "paper" / "figures" / "compare" / "fig_mixed_decoding_side_by_side_v6.jpg"

sys.path.insert(0, str(SCRATCH))
sys.path.insert(0, str(REPO))

import vocab_mixed_dfa as vmd
from vocab_diagrams import build_minimized_vocabulary_automaton

FEATURES = ("char", "dfa", "position", "position_from_end", "word")
FEATURE_LABELS = {
    "char": "current char",
    "dfa": "DFA state",
    "position": "position from beginning",
    "position_from_end": "position from end",
    "word": "word identity",
}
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


def tv_similarity_to_uniform(stream: str, words: list[str]) -> float:
    """Total variation similarity 1 - TV(P_gen, U) = sum_w min(P_gen(w), 1/|V|)."""
    K = len(words)
    if K < 2:
        return np.nan
    sorted_words = sorted(words, key=len, reverse=True)
    counts = Counter()
    i = 0
    while i < len(stream):
        matched = None
        for w in sorted_words:
            if stream.startswith(w, i):
                matched = w
                break
        if matched is not None:
            counts[matched] += 1
            i += len(matched)
        else:
            i += 1
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = np.array([counts[w] / total for w in words], dtype=float)
    u = 1.0 / K
    return 1.0 - 0.5 * float(np.sum(np.abs(probs - u)))


def compute_uniformity_curves(prog_grid: np.ndarray):
    runs = list(vmd.iter_runs())
    out = {}
    for bname, pred in [("low", lambda d: d < 29), ("high", lambda d: d >= 29)]:
        curves = []
        for r in runs:
            if len(r["words"]) < 2:
                continue
            rid = f"r{int(r['run_id']):02d}"
            npz = np.load(CKPT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
            dfa = build_minimized_vocabulary_automaton(list(r["words"]))
            n_dfa = len(dfa.dfa.states)
            if not pred(n_dfa):
                continue
            iters = np.asarray(npz["metric_iterations"], dtype=float)
            samples = [str(s) for s in npz["metric_rollout_samples"]]
            prog = iters / max(iters[-1], 1.0)
            vals = np.array([tv_similarity_to_uniform(s, r["words"]) for s in samples], dtype=float)
            curves.append(np.interp(prog_grid, prog, vals))
        arr = np.asarray(curves, dtype=float)
        out[bname] = (np.nanmean(arr, axis=0), np.nanstd(arr, axis=0))
    return out


def main():
    mp = json.loads((SCRATCH / "mixed_dfa_panels.json").read_text(encoding="utf-8"))
    ld = json.loads((SCRATCH / "learning_decode_by_dfa.json").read_text(encoding="utf-8"))

    panels = sorted(mp["panels"], key=lambda p: p["n_dfa_states"])
    # Exact 25 / 25 median split matching Figure 6
    bin_low_panels = panels[:25]
    bin_high_panels = panels[25:]
    split_dfa = bin_high_panels[0]["n_dfa_states"]
    print(f"Split at DFA={split_dfa}: low={len(bin_low_panels)} ({bin_low_panels[0]['n_dfa_states']}-{bin_low_panels[-1]['n_dfa_states']}), high={len(bin_high_panels)} ({bin_high_panels[0]['n_dfa_states']}-{bin_high_panels[-1]['n_dfa_states']})")

    # Mean DFA-state oracles per bin
    oracles = {}
    for bname, plist in [("low", bin_low_panels), ("high", bin_high_panels)]:
        oracles[bname] = {}
        for f in FEATURES:
            vals = [p["features"][f].get("dfa_oracle_cc", np.nan) for p in plist if f in p["features"]]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            oracles[bname][f] = float(np.mean(vals)) if vals else np.nan

    # Early learning progress grid (0.00 -> 0.21)
    prog_grid = np.linspace(0.0, 0.21, 15)
    unif_curves = compute_uniformity_curves(prog_grid)

    # Aggregate learning_decode_by_dfa runs into the same two bins
    low_tasks = {p["task"] for p in bin_low_panels}
    high_tasks = {p["task"] for p in bin_high_panels}

    def agg_learning(task_set, pc_key):
        feat_curves = {f: [] for f in FEATURES}
        we_curves = []
        n_curves = 0
        for run in ld["runs"]:
            if run["task"] not in task_set:
                continue
            snaps = sorted(run["snaps"], key=lambda s: float(s["progress"]))
            ps = np.array([float(s["progress"]) for s in snaps], dtype=float)
            if len(ps) < 2:
                continue
            n_curves += 1
            wes = np.array([float(s["word_err"]) for s in snaps], dtype=float)
            we_curves.append(np.interp(prog_grid, ps, wes))
            for f in FEATURES:
                ys = []
                for s in snaps:
                    fd = s["features"].get(f)
                    if fd is None or pc_key not in fd:
                        ys.append(np.nan)
                    else:
                        ys.append(chance_corr(float(fd[pc_key]), float(fd["chance"])))
                ys = np.array(ys, dtype=float)
                m = np.isfinite(ys)
                if np.count_nonzero(m) >= 2:
                    feat_curves[f].append(np.interp(prog_grid, ps[m], ys[m]))
        stats = {}
        for f in FEATURES:
            if feat_curves[f]:
                a = np.asarray(feat_curves[f], dtype=float)
                stats[f] = (np.nanmean(a, axis=0), np.nanstd(a, axis=0))
        we_a = np.asarray(we_curves, dtype=float)
        return stats, (np.nanmean(we_a, axis=0), np.nanstd(we_a, axis=0)), n_curves

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.2,
    })

    fig = plt.figure(figsize=(16.2, 10.3), facecolor="white")
    gs_L = gridspec.GridSpec(2, 2, left=0.055, right=0.465, top=0.915, bottom=0.415, wspace=0.22, hspace=0.28)
    gs_R = gridspec.GridSpec(2, 2, left=0.535, right=0.950, top=0.915, bottom=0.415, wspace=0.24, hspace=0.28)
    gs_CL = gridspec.GridSpec(1, 2, left=0.055, right=0.465, top=0.305, bottom=0.110, wspace=0.22)
    gs_CR = gridspec.GridSpec(1, 2, left=0.535, right=0.950, top=0.305, bottom=0.110, wspace=0.24)

    fig.text(0.055, 0.968, "A. Final readout vs # dimensions (PCA / random neurons)",
             fontsize=12.5, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(0.535, 0.968, "B. Readout & word uniformity over early learning (3 / 15 PCs)",
             fontsize=12.5, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(0.055, 0.348, "C. Within- and between-label cosine similarity over early learning",
             fontsize=12.5, fontweight="bold", ha="left", va="center", color="#111111")

    ks = np.arange(1, 21)

    # ================= LEFT 2x2 (A): Final readout vs # dims =================
    for col, (bname, plist, title) in enumerate([
        ("low", bin_low_panels, "DFA 4–29  (n=25)"),
        ("high", bin_high_panels, "DFA 29–49  (n=25)"),
    ]):
        for row, (field, ylab) in enumerate([
            ("by_k", "PCA\nchance-corr. acc."),
            ("by_k_neurons", "random neurons\nchance-corr. acc."),
        ]):
            ax = fig.add_subplot(gs_L[row, col])
            for f in FEATURES:
                col_c = FEATURE_COLORS[f]
                curves = []
                for p in plist:
                    fd = p["features"].get(f)
                    if not fd or field not in fd:
                        continue
                    ch = float(fd["chance"])
                    raw_arr = np.asarray(fd[field], dtype=float)[:20]
                    cc = np.array([chance_corr(v, ch) for v in raw_arr], dtype=float)
                    if len(cc) == 20:
                        curves.append(cc)
                if curves:
                    mean_c = np.nanmean(np.asarray(curves), axis=0)
                    ax.plot(ks, mean_c, color=col_c, lw=2.0, zorder=4)
                oc = oracles[bname][f]
                if np.isfinite(oc) and f != "dfa":
                    ax.axhline(oc, color=col_c, ls="--", lw=1.1, alpha=0.72, zorder=2)

            if row == 0:
                ax.set_title(title, pad=6)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("# neurons (k)" if row == 1 else "# PCs (k)")
            if col == 0:
                ax.set_ylabel(ylab)
            ax.set_xlim(1, 20)
            ax.set_xticks([5, 10, 15, 20])
            ax.set_ylim(-0.04, 1.05)
            ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
            ax.grid(True, alpha=0.22)

    # ================= RIGHT 2x2 (B): Early learning + word entropy =================
    for col, (bname, tset, title_prefix) in enumerate([
        ("low", low_tasks, "DFA 4–29"),
        ("high", high_tasks, "DFA 29–49"),
    ]):
        unif_mean, unif_std = unif_curves[bname]
        for row, (pc_key, ylab) in enumerate([
            ("pc3", "3 PCs\nchance-corr. acc."),
            ("pc15", "15 PCs\nchance-corr. acc."),
        ]):
            ax = fig.add_subplot(gs_R[row, col])
            stats, (we_m, we_s), n_curves = agg_learning(tset, pc_key)

            for f in FEATURES:
                col_c = FEATURE_COLORS[f]
                if f in stats:
                    ym, ys = stats[f]
                    ax.fill_between(prog_grid, np.clip(ym - ys, 0, 1), np.clip(ym + ys, 0, 1),
                                    color=col_c, alpha=0.14, zorder=2)
                    ax.plot(prog_grid, ym, color=col_c, lw=2.0, zorder=4)
                oc = oracles[bname][f]
                if np.isfinite(oc) and f != "dfa":
                    ax.axhline(oc, color=col_c, ls="--", lw=1.1, alpha=0.70, zorder=2)

            ax2 = ax.twinx()
            # Word accuracy = 1 - word_err (dotted black, completely separate from dashed oracle)
            wa_m = 1.0 - we_m
            ax2.fill_between(prog_grid, np.clip(wa_m - we_s, 0, 1), np.clip(wa_m + we_s, 0, 1),
                             color="#222222", alpha=0.09, zorder=1)
            ax2.plot(prog_grid, wa_m, color="#111111", ls=":", lw=2.3, zorder=5)
            # Similarity to uniform training dist: 1 - TV(P_gen, U) (dotted deep indigo)
            ax2.fill_between(prog_grid, np.clip(unif_mean - unif_std, 0, 1), np.clip(unif_mean + unif_std, 0, 1),
                             color="#4B3B99", alpha=0.10, zorder=2)
            ax2.plot(prog_grid, unif_mean, color="#4B3B99", ls=":", lw=2.3, zorder=6)

            ax2.set_ylim(-0.04, 1.05)
            ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            if col == 0:
                ax2.set_yticklabels([])
                ax2.tick_params(axis="y", length=0)
            else:
                ax2.tick_params(axis="y", colors="#333333", labelsize=8.8)
                ax2.set_ylabel("word acc. / 1 − TV(P, U)", color="#333333", fontsize=9.0, labelpad=4)

            if row == 0:
                ax.set_title(f"{title_prefix}  (n=25 vocabs, {n_curves} curves)", pad=6)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("progress")
            if col == 0:
                ax.set_ylabel(ylab)
            ax.set_xlim(0.0, 0.21)
            ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
            ax.set_ylim(-0.04, 1.05)
            ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
            ax.grid(True, alpha=0.22)

    # ================= ROW 3 (C): Within- & Between-label cosine over early learning =================
    cos_data = json.loads((SCRATCH / "cosine_over_learning.json").read_text(encoding="utf-8"))

    def agg_cosine(task_set, kind: str):
        feat_curves = {f: [] for f in FEATURES}
        for run in cos_data["runs"]:
            if run["task"] not in task_set:
                continue
            snaps = sorted(run["snaps"], key=lambda s: float(s["progress"]))
            ps = np.array([float(s["progress"]) for s in snaps], dtype=float)
            if len(ps) < 2:
                continue
            for f in FEATURES:
                ys = np.array([
                    np.nan if s[kind].get(f) is None else float(s[kind][f])
                    for s in snaps
                ], dtype=float)
                m = np.isfinite(ys)
                if np.count_nonzero(m) >= 2:
                    feat_curves[f].append(np.interp(prog_grid, ps[m], ys[m]))
        stats = {}
        for f in FEATURES:
            if feat_curves[f]:
                a = np.asarray(feat_curves[f], dtype=float)
                stats[f] = (np.nanmean(a, axis=0), np.nanstd(a, axis=0))
        return stats

    # Left pair (under A): Within-label cosine (DFA 4-29, DFA 29-49)
    for col, (tset, title) in enumerate([
        (low_tasks, "Within-label · DFA 4–29"),
        (high_tasks, "Within-label · DFA 29–49"),
    ]):
        ax = fig.add_subplot(gs_CL[0, col])
        stats = agg_cosine(tset, "within")
        for f in FEATURES:
            if f not in stats:
                continue
            col_c = FEATURE_COLORS[f]
            ym, ys = stats[f]
            ax.fill_between(prog_grid, ym - ys, ym + ys, color=col_c, alpha=0.14, zorder=2)
            ax.plot(prog_grid, ym, color=col_c, lw=2.0, zorder=4)
        ax.axhline(0.0, color="#666666", ls=":", lw=0.9, alpha=0.75)
        ax.set_title(title, pad=6)
        ax.set_xlabel("progress")
        if col == 0:
            ax.set_ylabel("within-label cosine")
        ax.set_xlim(0.0, 0.21)
        ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
        ax.set_ylim(-0.22, 1.02)
        ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.22)

    # Right pair (under B): Between-label cosine (DFA 4-29, DFA 29-49)
    for col, (tset, title) in enumerate([
        (low_tasks, "Between-label · DFA 4–29"),
        (high_tasks, "Between-label · DFA 29–49"),
    ]):
        ax = fig.add_subplot(gs_CR[0, col])
        stats = agg_cosine(tset, "between")
        for f in FEATURES:
            if f not in stats:
                continue
            col_c = FEATURE_COLORS[f]
            ym, ys = stats[f]
            ax.fill_between(prog_grid, ym - ys, ym + ys, color=col_c, alpha=0.14, zorder=2)
            ax.plot(prog_grid, ym, color=col_c, lw=2.0, zorder=4)
        ax.axhline(0.0, color="#666666", ls=":", lw=0.9, alpha=0.75)
        ax.set_title(title, pad=6)
        ax.set_xlabel("progress")
        if col == 0:
            ax.set_ylabel("between-label cosine")
        ax.set_xlim(0.0, 0.21)
        ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
        ax.set_ylim(-0.22, 0.28)
        ax.set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2])
        ax.grid(True, alpha=0.22)

    # Shared two-row bottom legend: Row 1 = 5 lexical features; Row 2 = oracle + behavioral curves (separate!)
    feat_handles = [
        Line2D([0], [0], color=FEATURE_COLORS[f], lw=2.2, label=FEATURE_LABELS[f])
        for f in FEATURES
    ]
    ref_handles = [
        Line2D([0], [0], color="#777777", lw=1.3, ls="--", label="DFA-state oracle (colored per feature)"),
        Line2D([0], [0], color="#111111", lw=2.3, ls=":", label="word accuracy (1 − word err)"),
        Line2D([0], [0], color="#4B3B99", lw=2.3, ls=":", label="uniformity similarity (1 − TV(P, U))"),
    ]
    fig.legend(
        handles=feat_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.036),
        ncol=5,
        frameon=False,
        fontsize=9.8,
        handlelength=2.0,
        columnspacing=1.8,
        handletextpad=0.5,
    )
    fig.legend(
        handles=ref_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.006),
        ncol=3,
        frameon=False,
        fontsize=9.6,
        handlelength=2.2,
        columnspacing=2.2,
        handletextpad=0.5,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
