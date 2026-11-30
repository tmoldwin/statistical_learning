"""Generate Figure 6 v7: Two exemplar languages (DFA=15 vs DFA=49) on top + 50-vocab DFA-scaling summary on bottom.

Top-left 2x2 (A): Final readout vs # dimensions (PCA / random neurons) for two specific vocabularies:
                  Low-DFA exemplar: mixeddfa_r06_ns (DFA=15, 4 words: sake, cement, gleam, bet)
                  High-DFA exemplar: mixeddfa_r41_ns (DFA=49, 21 words)
Top-right 2x2 (B): Early learning progress (0.00-0.21) in 3 PCs and 15 PCs for the same two languages,
                   with separate dotted black word accuracy (1 - word err) and dotted indigo
                   uniformity similarity (1 - TV(P, U)) on the right axis.
Bottom row 1x4 (C): Summary across ALL 50 vocabularies (x = DFA states):
                    C1: Final decoding at k=10 PCs vs DFA states
                    C2: Final decoding at k=10 random neurons vs DFA states
                    C3: Early-learning decoding (15 PCs, progress=0.05) vs DFA states
                    C4: Early cosine reorganization (Delta within-label cosine, progress 0 -> 0.21) vs DFA states
"""

from __future__ import annotations

import json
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
OUT_PATH = REPO / "paper" / "figures" / "compare" / "fig_mixed_decoding_side_by_side_v7.jpg"

sys.path.insert(0, str(SCRATCH))
sys.path.insert(0, str(REPO))

import vocab_mixed_dfa as vmd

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

LOW_TASK = "mixeddfa_r06_ns"   # DFA=15, 4 words (same as Fig 4 & Fig 5E)
HIGH_TASK = "mixeddfa_r41_ns"  # DFA=49, 21 words (same as Fig 5E)


def chance_corr(acc: float, chance: float) -> float:
    if not np.isfinite(acc) or not np.isfinite(chance) or chance >= 0.9999:
        return np.nan
    return (acc - chance) / (1.0 - chance)


def tv_similarity_to_uniform(stream: str, words: list[str]) -> float:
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
    return 1.0 - 0.5 * float(np.sum(np.abs(probs - 1.0 / K)))


def fit_poly(x, y, deg=2):
    m = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[m], y[m]
    if len(xm) < deg + 2:
        return None, None
    coef = np.polyfit(xm, ym, deg)
    xs = np.linspace(xm.min(), xm.max(), 160)
    return xs, np.polyval(coef, xs)


def get_task_uniformity_curve(run_id: int, words: list[str], prog_grid: np.ndarray):
    npz = np.load(CKPT_DIR / f"r{run_id:02d}_seed1.npz", allow_pickle=True)
    iters = np.asarray(npz["metric_iterations"], dtype=float)
    samples = [str(s) for s in npz["metric_rollout_samples"]]
    prog = iters / max(iters[-1], 1.0)
    vals = np.array([tv_similarity_to_uniform(s, words) for s in samples], dtype=float)
    return np.interp(prog_grid, prog, vals)


def main():
    mp = json.loads((SCRATCH / "mixed_dfa_panels.json").read_text(encoding="utf-8"))
    ld = json.loads((SCRATCH / "learning_decode_by_dfa.json").read_text(encoding="utf-8"))
    cos_data = json.loads((SCRATCH / "cosine_over_learning.json").read_text(encoding="utf-8"))

    panels_by_task = {p["task"]: p for p in mp["panels"]}
    runs_meta = {r["task"]: r for r in vmd.iter_runs()}

    low_p = panels_by_task[LOW_TASK]
    high_p = panels_by_task[HIGH_TASK]
    prog_grid = np.linspace(0.0, 0.21, 15)

    def agg_task_learning(task_name: str, pc_key: str):
        feat_curves = {f: [] for f in FEATURES}
        we_curves = []
        n_seeds = 0
        for run in ld["runs"]:
            if run["task"] != task_name:
                continue
            snaps = sorted(run["snaps"], key=lambda s: float(s["progress"]))
            ps = np.array([float(s["progress"]) for s in snaps], dtype=float)
            if len(ps) < 2:
                continue
            n_seeds += 1
            wes = np.array([float(s["word_err"]) for s in snaps], dtype=float)
            we_curves.append(np.interp(prog_grid, ps, wes))
            for f in FEATURES:
                ys = np.array([
                    chance_corr(float(s["features"][f][pc_key]), float(s["features"][f]["chance"]))
                    if (f in s["features"] and pc_key in s["features"][f]) else np.nan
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
        we_a = np.asarray(we_curves, dtype=float)
        return stats, (np.nanmean(we_a, axis=0), np.nanstd(we_a, axis=0)), n_seeds

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.labelsize": 9.6,
        "axes.titlesize": 10.0,
    })

    fig = plt.figure(figsize=(16.4, 10.4), facecolor="white")
    gs_L = gridspec.GridSpec(2, 2, left=0.055, right=0.465, top=0.915, bottom=0.420, wspace=0.22, hspace=0.28)
    gs_R = gridspec.GridSpec(2, 2, left=0.535, right=0.945, top=0.915, bottom=0.420, wspace=0.24, hspace=0.28)
    gs_C = gridspec.GridSpec(1, 4, left=0.055, right=0.945, top=0.305, bottom=0.112, wspace=0.26)

    fig.text(0.055, 0.968, "A. Final readout vs # dimensions (low- vs. high-DFA exemplar)",
             fontsize=12.4, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(0.535, 0.968, "B. Early learning dynamics (3 / 15 PCs; same two exemplars)",
             fontsize=12.4, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(0.055, 0.348, "C. Summary across vocabularies (DFA ≥ 10, n = 45) versus minimal DFA size",
             fontsize=12.4, fontweight="bold", ha="left", va="center", color="#111111")

    ks = np.arange(1, 21)
    exemplars = [
        (low_p, f"Low DFA: DFA={low_p['n_dfa_states']} ({low_p['n_words']}w)"),
        (high_p, f"High DFA: DFA={high_p['n_dfa_states']} ({high_p['n_words']}w)"),
    ]

    # ================= TOP-LEFT 2x2 (A): Exemplar final readout vs # dims =================
    for col, (p, title) in enumerate(exemplars):
        for row, (field, ylab) in enumerate([
            ("by_k", "PCA\nchance-corr. acc."),
            ("by_k_neurons", "random neurons\nchance-corr. acc."),
        ]):
            ax = fig.add_subplot(gs_L[row, col])
            for f in FEATURES:
                col_c = FEATURE_COLORS[f]
                fd = p["features"].get(f)
                if fd and field in fd:
                    ch = float(fd["chance"])
                    raw = np.asarray(fd[field], dtype=float)[:20]
                    cc = np.array([chance_corr(v, ch) for v in raw], dtype=float)
                    ax.plot(ks[: len(cc)], cc, color=col_c, lw=2.1, zorder=4)
                oc = fd.get("dfa_oracle_cc", np.nan) if fd else np.nan
                if oc is not None and np.isfinite(oc) and f != "dfa":
                    ax.axhline(oc, color=col_c, ls="--", lw=1.1, alpha=0.72, zorder=2)

            if row == 0:
                ax.set_title(title, pad=6)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("# dims (k): PCs (top) / neurons (bottom)")
            if col == 0:
                ax.set_ylabel(ylab)
            ax.set_xlim(1, 20)
            ax.set_xticks([5, 10, 15, 20])
            ax.set_ylim(-0.04, 1.05)
            ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
            ax.grid(True, alpha=0.22)

    # ================= TOP-RIGHT 2x2 (B): Exemplar early learning =================
    for col, (p, title) in enumerate(exemplars):
        tname = p["task"]
        rid = int(runs_meta[tname]["run_id"])
        unif_c = get_task_uniformity_curve(rid, p["words"], prog_grid)

        for row, (pc_key, ylab) in enumerate([
            ("pc3", "3 PCs\nchance-corr. acc."),
            ("pc15", "15 PCs\nchance-corr. acc."),
        ]):
            ax = fig.add_subplot(gs_R[row, col])
            stats, (we_m, we_s), n_seeds = agg_task_learning(tname, pc_key)

            for f in FEATURES:
                col_c = FEATURE_COLORS[f]
                if f in stats:
                    ym, ys = stats[f]
                    if n_seeds > 1:
                        ax.fill_between(prog_grid, np.clip(ym - ys, 0, 1), np.clip(ym + ys, 0, 1),
                                        color=col_c, alpha=0.14, zorder=2)
                    ax.plot(prog_grid, ym, color=col_c, lw=2.1, zorder=4)
                fd = p["features"].get(f)
                oc = fd.get("dfa_oracle_cc", np.nan) if fd else np.nan
                if oc is not None and np.isfinite(oc) and f != "dfa":
                    ax.axhline(oc, color=col_c, ls="--", lw=1.1, alpha=0.70, zorder=2)

            ax2 = ax.twinx()
            wa_m = 1.0 - we_m
            if n_seeds > 1:
                ax2.fill_between(prog_grid, np.clip(wa_m - we_s, 0, 1), np.clip(wa_m + we_s, 0, 1),
                                 color="#222222", alpha=0.09, zorder=1)
            ax2.plot(prog_grid, wa_m, color="#111111", ls=":", lw=2.3, zorder=5)
            ax2.plot(prog_grid, unif_c, color="#4B3B99", ls=":", lw=2.3, zorder=6)

            ax2.set_ylim(-0.04, 1.05)
            ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            if col == 0:
                ax2.set_yticklabels([])
                ax2.tick_params(axis="y", length=0)
            else:
                ax2.tick_params(axis="y", colors="#333333", labelsize=8.8)
                ax2.set_ylabel("word acc. / 1 − TV(P, U)", color="#333333", fontsize=9.0, labelpad=4)

            if row == 0:
                seed_tag = f" ({n_seeds} seeds)" if n_seeds > 1 else " (seed 1)"
                ax.set_title(title + seed_tag, pad=6)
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

    # ================= BOTTOM ROW (C1-C4): Summary across ALL 50 vocabularies vs DFA states =================
    # Filter DFA >= 10 (n=45) so all 5 lexical features are non-degenerate (consistent with Fig 5H-I)
    valid_panels = [p for p in mp["panels"] if p["n_dfa_states"] >= 10]
    dfas_all = np.array([float(p["n_dfa_states"]) for p in valid_panels], dtype=float)

    # C1: Final decoding at k=10 PCs vs DFA states
    axC1 = fig.add_subplot(gs_C[0, 0])
    for f in FEATURES:
        col_c = FEATURE_COLORS[f]
        ys = []
        for p in valid_panels:
            fd = p["features"].get(f)
            if fd and len(fd.get("by_k", [])) >= 10:
                ys.append(chance_corr(float(fd["by_k"][9]), float(fd["chance"])))
            else:
                ys.append(np.nan)
        ys = np.array(ys, dtype=float)
        axC1.scatter(dfas_all, ys, s=20, color=col_c, alpha=0.68, edgecolors="white", linewidths=0.3, zorder=3)
        xs_f, ys_f = fit_poly(dfas_all, ys, deg=2)
        if xs_f is not None:
            axC1.plot(xs_f, ys_f, color=col_c, lw=2.0, zorder=4)
    axC1.set_title("Final decoding (10 PCs)", pad=6)
    axC1.set_xlabel("DFA states")
    axC1.set_ylabel("chance-corr. acc.")
    axC1.set_xlim(10, 51)
    axC1.set_ylim(-0.04, 1.05)
    axC1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axC1.grid(True, alpha=0.22)

    # C2: Final decoding at k=10 random neurons vs DFA states
    axC2 = fig.add_subplot(gs_C[0, 1])
    for f in FEATURES:
        col_c = FEATURE_COLORS[f]
        ys = []
        for p in valid_panels:
            fd = p["features"].get(f)
            if fd and len(fd.get("by_k_neurons", [])) >= 10:
                ys.append(chance_corr(float(fd["by_k_neurons"][9]), float(fd["chance"])))
            else:
                ys.append(np.nan)
        ys = np.array(ys, dtype=float)
        axC2.scatter(dfas_all, ys, s=20, color=col_c, alpha=0.68, edgecolors="white", linewidths=0.3, zorder=3)
        xs_f, ys_f = fit_poly(dfas_all, ys, deg=2)
        if xs_f is not None:
            axC2.plot(xs_f, ys_f, color=col_c, lw=2.0, zorder=4)
    axC2.set_title("Final decoding (10 neurons)", pad=6)
    axC2.set_xlabel("DFA states")
    axC2.set_ylabel("chance-corr. acc.")
    axC2.set_xlim(10, 51)
    axC2.set_ylim(-0.04, 1.05)
    axC2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axC2.grid(True, alpha=0.22)

    # C3: Early-learning decoding (15 PCs at progress=0.05) vs DFA states (seed 1 per vocab)
    axC3 = fig.add_subplot(gs_C[0, 2])
    seed1_ld = {r["task"]: r for r in ld["runs"] if int(r["seed"]) == 1}
    for f in FEATURES:
        col_c = FEATURE_COLORS[f]
        xs_l, ys_l = [], []
        for p in valid_panels:
            run = seed1_ld.get(p["task"])
            if not run:
                continue
            snaps = sorted(run["snaps"], key=lambda s: float(s["progress"]))
            ps = np.array([float(s["progress"]) for s in snaps], dtype=float)
            ys = np.array([
                chance_corr(float(s["features"][f]["pc15"]), float(s["features"][f]["chance"]))
                if (f in s["features"] and "pc15" in s["features"][f]) else np.nan
                for s in snaps
            ], dtype=float)
            m = np.isfinite(ys)
            if np.count_nonzero(m) >= 2:
                xs_l.append(float(p["n_dfa_states"]))
                ys_l.append(float(np.interp(0.05, ps[m], ys[m])))
        xs_l, ys_l = np.array(xs_l), np.array(ys_l)
        axC3.scatter(xs_l, ys_l, s=20, color=col_c, alpha=0.68, edgecolors="white", linewidths=0.3, zorder=3)
        xs_f, ys_f = fit_poly(xs_l, ys_l, deg=2)
        if xs_f is not None:
            axC3.plot(xs_f, ys_f, color=col_c, lw=2.0, zorder=4)
    axC3.set_title("Early learning (15 PCs, prog=0.05)", pad=6)
    axC3.set_xlabel("DFA states")
    axC3.set_ylabel("chance-corr. acc.")
    axC3.set_xlim(10, 51)
    axC3.set_ylim(-0.04, 1.05)
    axC3.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axC3.grid(True, alpha=0.22)

    # C4: Early within-label cosine reorganization (Delta cosine: prog 0 -> 0.21) vs DFA states
    axC4 = fig.add_subplot(gs_C[0, 3])
    cos_by_task = {r["task"]: r for r in cos_data["runs"]}
    for f in FEATURES:
        col_c = FEATURE_COLORS[f]
        xs_c, ys_c = [], []
        for p in valid_panels:
            run = cos_by_task.get(p["task"])
            if not run:
                continue
            snaps = sorted(run["snaps"], key=lambda s: float(s["progress"]))
            ps = np.array([float(s["progress"]) for s in snaps], dtype=float)
            ys = np.array([
                np.nan if s["within"].get(f) is None else float(s["within"][f])
                for s in snaps
            ], dtype=float)
            m = np.isfinite(ys)
            if np.count_nonzero(m) >= 2:
                y0 = float(np.interp(0.0, ps[m], ys[m]))
                y1 = float(np.interp(0.21, ps[m], ys[m]))
                xs_c.append(float(p["n_dfa_states"]))
                ys_c.append(y1 - y0)
        xs_c, ys_c = np.array(xs_c), np.array(ys_c)
        axC4.scatter(xs_c, ys_c, s=20, color=col_c, alpha=0.68, edgecolors="white", linewidths=0.3, zorder=3)
        xs_f, ys_f = fit_poly(xs_c, ys_c, deg=1)
        if xs_f is not None:
            axC4.plot(xs_f, ys_f, color=col_c, lw=2.0, zorder=4)
    axC4.axhline(0.0, color="#666666", ls=":", lw=0.9, alpha=0.8)
    axC4.set_title("Early geometry shift (Δ within cos)", pad=6)
    axC4.set_xlabel("DFA states")
    axC4.set_ylabel("Δ within-label cosine (0 → 0.21)")
    axC4.set_xlim(10, 51)
    axC4.set_ylim(-0.72, 0.72)
    axC4.set_yticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    axC4.grid(True, alpha=0.22)

    # Shared two-row bottom legend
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
