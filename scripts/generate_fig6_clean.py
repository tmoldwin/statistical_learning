"""Generate symmetric 2x4 Figure 6: Row 1 = Raw chance-corrected accuracy; Row 2 = Paired excess over DFA-state oracle.

Left 2x2 (A): Final PCA readout vs # PCs (1..20 // 100 star = all 100 PCs) for DFA 4-29 (n=25) & DFA 29-49 (n=25).
              Top = Raw chance-corr. acc. (no oracle lines); Bottom = Paired excess (Acc_cc - DFA oracle).
Right 2x2 (B): Early learning dynamics (15 PCs, progress 0.00-0.21) for DFA 4-29 & DFA 29-49,
               with dotted black word accuracy (1 - word err) and dotted indigo uniformity similarity (1 - TV(P, U)).
               Top = Raw chance-corr. acc. (no oracle lines); Bottom = Paired excess (Acc_cc - DFA oracle).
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
OUT_PATH = REPO / "paper" / "figures" / "compare" / "fig_mixed_decoding_raw_and_paired_v7.jpg"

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


def mean_sem(arr: np.ndarray):
    n = np.maximum(np.sum(np.isfinite(arr), axis=0), 1)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(n)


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
            n_dfa = len(build_minimized_vocabulary_automaton(list(r["words"])).dfa.states)
            if not pred(n_dfa):
                continue
            iters = np.asarray(npz["metric_iterations"], dtype=float)
            samples = [str(s) for s in npz["metric_rollout_samples"]]
            prog = iters / max(iters[-1], 1.0)
            vals = np.array([tv_similarity_to_uniform(s, r["words"]) for s in samples], dtype=float)
            curves.append(np.interp(prog_grid, prog, vals))
        out[bname] = mean_sem(np.asarray(curves, dtype=float))
    return out


def main():
    mp = json.loads((SCRATCH / "mixed_dfa_panels.json").read_text(encoding="utf-8"))
    ld = json.loads((SCRATCH / "learning_decode_by_dfa.json").read_text(encoding="utf-8"))

    panels = sorted(mp["panels"], key=lambda p: p["n_dfa_states"])
    bin_low_panels = panels[:25]
    bin_high_panels = panels[25:]

    task_oracles: dict[str, dict[str, float]] = {}
    for p in panels:
        task_oracles[p["task"]] = {}
        for f in FEATURES:
            if f == "dfa":
                task_oracles[p["task"]][f] = 1.0
            else:
                v = p["features"].get(f, {}).get("dfa_oracle_cc", np.nan)
                task_oracles[p["task"]][f] = float(v) if (v is not None and np.isfinite(v)) else np.nan

    prog_grid = np.linspace(0.0, 0.21, 15)
    unif_curves = compute_uniformity_curves(prog_grid)

    low_tasks = {p["task"] for p in bin_low_panels}
    high_tasks = {p["task"] for p in bin_high_panels}

    def agg_learning(task_set, pc_key: str, subtract_oracle: bool):
        feat_curves = {f: [] for f in FEATURES}
        we_curves = []
        n_curves = 0
        for run in ld["runs"]:
            t = run["task"]
            if t not in task_set:
                continue
            snaps = sorted(run["snaps"], key=lambda s: float(s["progress"]))
            ps = np.array([float(s["progress"]) for s in snaps], dtype=float)
            if len(ps) < 2:
                continue
            n_curves += 1
            wes = np.array([float(s["word_err"]) for s in snaps], dtype=float)
            we_curves.append(np.interp(prog_grid, ps, wes))
            for f in FEATURES:
                oc = task_oracles.get(t, {}).get(f, np.nan) if subtract_oracle else 0.0
                if subtract_oracle and not np.isfinite(oc):
                    continue
                ys = np.array([
                    chance_corr(float(s["features"][f][pc_key]), float(s["features"][f]["chance"])) - oc
                    if (f in s["features"] and pc_key in s["features"][f]) else np.nan
                    for s in snaps
                ], dtype=float)
                m = np.isfinite(ys)
                if np.count_nonzero(m) >= 2:
                    feat_curves[f].append(np.interp(prog_grid, ps[m], ys[m]))
        stats = {}
        for f in FEATURES:
            if feat_curves[f]:
                stats[f] = mean_sem(np.asarray(feat_curves[f], dtype=float))
        return stats, mean_sem(np.asarray(we_curves, dtype=float)), n_curves

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.2,
    })

    fig = plt.figure(figsize=(18.8, 7.25), facecolor="white")
    gs_L = gridspec.GridSpec(2, 2, left=0.050, right=0.378, top=0.870, bottom=0.175, wspace=0.22, hspace=0.30)
    gs_R = gridspec.GridSpec(2, 2, left=0.438, right=0.752, top=0.870, bottom=0.175, wspace=0.23, hspace=0.30)
    gs_C = gridspec.GridSpec(2, 1, left=0.848, right=0.985, top=0.870, bottom=0.175, hspace=0.30)

    fig.text(0.012, 0.945, "A", fontsize=15.5, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(0.405, 0.945, "B", fontsize=15.5, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(0.812, 0.945, "C", fontsize=15.5, fontweight="bold", ha="left", va="center", color="#111111")

    ks = np.arange(1, 21)
    x_full = 23.8

    # ================= LEFT 2x2 (A): Top = Raw PCA; Bottom = Paired excess (both with broken-axis full H=100) =================
    for col, (bname, plist, title) in enumerate([
        ("low", bin_low_panels, "DFA 4–29  (n=25)"),
        ("high", bin_high_panels, "DFA 29–49  (n=25)"),
    ]):
        for row, (subtract_oracle, ylab, ylim, yticks) in enumerate([
            (False, "raw PCA\nchance-corr. acc.", (-0.04, 1.05), [0.0, 0.25, 0.50, 0.75, 1.00]),
            (True, "paired PCA\nAcc − DFA oracle", (-0.72, 0.50), [-0.50, -0.25, 0.00, 0.25, 0.50]),
        ]):
            ax = fig.add_subplot(gs_L[row, col])
            if subtract_oracle:
                ax.axhline(0.0, color="#333333", ls="--", lw=1.25, alpha=0.85, zorder=2)

            for f in FEATURES:
                col_c = FEATURE_COLORS[f]
                curves, fulls = [], []
                for p in plist:
                    oc = task_oracles[p["task"]][f] if subtract_oracle else 0.0
                    fd = p["features"].get(f)
                    if not fd or "by_k" not in fd or (subtract_oracle and not np.isfinite(oc)):
                        continue
                    ch = float(fd["chance"])
                    raw_arr = np.asarray(fd["by_k"], dtype=float)[:20]
                    vals = np.array([chance_corr(v, ch) - oc for v in raw_arr], dtype=float)
                    if len(vals) == 20:
                        curves.append(vals)
                    fv = fd.get("full_hidden_cc", np.nan)
                    if fv is not None and np.isfinite(fv):
                        fulls.append(float(fv) - oc)

                if curves:
                    ym, yse = mean_sem(np.asarray(curves, dtype=float))
                    lo = np.clip(ym - yse, 0, 1) if not subtract_oracle else ym - yse
                    hi = np.clip(ym + yse, 0, 1) if not subtract_oracle else ym + yse
                    ax.fill_between(ks, lo, hi, color=col_c, alpha=0.18, zorder=3)
                    ax.plot(ks, ym, color=col_c, lw=2.1, zorder=4)
                    if fulls:
                        fm, fse = float(np.mean(fulls)), float(np.std(fulls) / np.sqrt(len(fulls)))
                        ax.plot([20, x_full], [ym[-1], fm], color=col_c, ls=":", lw=1.0, alpha=0.55, zorder=3)
                        ax.errorbar(
                            [x_full], [fm], yerr=[fse],
                            fmt="*", markersize=8.5, color=col_c, ecolor=col_c,
                            elinewidth=1.2, capsize=2.2, markeredgecolor="white", markeredgewidth=0.35,
                            zorder=6,
                        )

            ax.axvline(21.9, color="#DDDDDD", ls="-", lw=4.5, zorder=1)
            ax.text(21.9, ylim[0], "//", ha="center", va="center", fontsize=9.5,
                    fontweight="bold", color="#555555", clip_on=False, zorder=8)

            ax.set_xlim(1, 25.2)
            ax.set_xticks([5, 10, 15, 20, x_full])
            if row == 0:
                ax.set_title(title, pad=6)
                ax.set_xticklabels([])
            else:
                ax.set_xticklabels(["5", "10", "15", "20", "100"])
                ax.set_xlabel("# PCs (k)")
            if col == 0:
                ax.set_ylabel(ylab)
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.grid(True, alpha=0.22)

    # ================= RIGHT 2x2 (B): Early learning (all 100 PCs / full H) — Top = Raw; Bottom = Paired excess =================
    for col, (bname, tset, title_prefix) in enumerate([
        ("low", low_tasks, "DFA 4–29"),
        ("high", high_tasks, "DFA 29–49"),
    ]):
        unif_mean, unif_se = unif_curves[bname]
        for row, (subtract_oracle, ylab, ylim, yticks) in enumerate([
            (False, "raw (all PCs)\nchance-corr. acc.", (-0.04, 1.05), [0.0, 0.25, 0.50, 0.75, 1.00]),
            (True, "paired (all PCs)\nAcc − DFA oracle", (-0.72, 0.50), [-0.50, -0.25, 0.00, 0.25, 0.50]),
        ]):
            ax = fig.add_subplot(gs_R[row, col])
            if subtract_oracle:
                ax.axhline(0.0, color="#333333", ls="--", lw=1.25, alpha=0.85, zorder=2)

            stats, (we_m, we_se), n_curves = agg_learning(tset, "full", subtract_oracle=subtract_oracle)
            for f in FEATURES:
                col_c = FEATURE_COLORS[f]
                if f in stats:
                    ym, yse = stats[f]
                    lo = np.clip(ym - yse, 0, 1) if not subtract_oracle else ym - yse
                    hi = np.clip(ym + yse, 0, 1) if not subtract_oracle else ym + yse
                    ax.fill_between(prog_grid, lo, hi, color=col_c, alpha=0.18, zorder=3)
                    ax.plot(prog_grid, ym, color=col_c, lw=2.1, zorder=4)

            ax2 = ax.twinx()
            wa_m = 1.0 - we_m
            ax2.fill_between(prog_grid, np.clip(wa_m - we_se, 0, 1), np.clip(wa_m + we_se, 0, 1),
                             color="#222222", alpha=0.10, zorder=1)
            ax2.plot(prog_grid, wa_m, color="#111111", ls=":", lw=2.2, zorder=5)

            ax2.set_ylim(-0.04, 1.05)
            ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
            if col == 0:
                ax2.set_yticklabels([])
                ax2.tick_params(axis="y", length=0)
            else:
                ax2.tick_params(axis="y", colors="#333333", labelsize=8.8)
                ax2.set_ylabel("word accuracy", color="#333333", fontsize=9.0, labelpad=4)

            if row == 0:
                ax.set_title(f"{title_prefix}  (n=25 vocabs, {n_curves} curves)", pad=6)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("progress")
            if col == 0:
                ax.set_ylabel(ylab)
            ax.set_xlim(0.0, 0.21)
            ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.grid(True, alpha=0.22)

    # ================= RIGHT COLUMN (C): Word-identity readout vs letters remaining until word end (raw top, paired bottom) =================
    sys.path.insert(0, str(REPO / "scripts"))
    from plot_word_readout_by_position import rollout_model, eval_word_by_pos

    runs = list(vmd.iter_runs())
    m_end_raw = {"full": [], "pca5": []}
    m_end_pair = {"full": [], "pca5": []}
    for r in runs:
        words = list(r["words"])
        if len(words) < 3:
            continue
        rid = f"r{int(r['run_id']):02d}"
        npz = np.load(CKPT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
        hs, w_t, pb, pe, ds = rollout_model(npz, words, n_steps=1800, seed=42)
        re = eval_word_by_pos(hs, w_t, pe, ds, max_pos=6)
        if re is None:
            continue
        f_e, p_e, o_e = re
        m_end_raw["full"].append(f_e)
        m_end_raw["pca5"].append(p_e)
        m_end_pair["full"].append(f_e - o_e)
        m_end_pair["pca5"].append(p_e - o_e)

    COL_FULL = "#D55E00"  # word identity canonical color
    COL_PCA5 = "#0072B2"  # dominant DFA subspace (top 5 PCs)
    xs_pos = np.arange(6)
    for row, (data_dict, paired, ylab, ylim, yticks) in enumerate([
        (m_end_raw, False, "raw word\nchance-corr. acc.", (-0.04, 1.05), [0.0, 0.25, 0.50, 0.75, 1.00]),
        (m_end_pair, True, "paired word\nAcc − DFA oracle", (-0.75, 1.05), [-0.50, 0.00, 0.50, 1.00]),
    ]):
        axC = fig.add_subplot(gs_C[row, 0])
        if paired:
            axC.axhline(0.0, color="#333333", ls="--", lw=1.25, alpha=0.85, zorder=2)
        for key, col_c, mk in [("full", COL_FULL, "o"), ("pca5", COL_PCA5, "s")]:
            arr = np.asarray(data_dict[key], dtype=float)
            ym, yse = mean_sem(arr)
            ym, yse = ym[::-1], yse[::-1]
            mask = np.isfinite(ym)
            axC.fill_between(xs_pos[mask], ym[mask] - yse[mask], ym[mask] + yse[mask], color=col_c, alpha=0.18, zorder=2)
            axC.plot(xs_pos[mask], ym[mask], color=col_c, lw=2.2, marker=mk, markersize=5.4,
                     markeredgecolor="white", markeredgewidth=0.45, zorder=4)
        axC.set_xticks(xs_pos)
        if row == 0:
            axC.set_title("n=46 vocabs", pad=6)
            axC.set_xticklabels([])
        else:
            axC.set_xticklabels([f"{int(v)}" + ("\n(end)" if v == 0 else "") for v in xs_pos[::-1]])
            axC.set_xlabel("letters remaining")
        axC.set_ylabel(ylab)
        axC.set_ylim(*ylim)
        axC.set_yticks(yticks)
        axC.grid(True, alpha=0.22)

    # Shared two-row bottom legend across A, B, and C
    feat_handles = [
        Line2D([0], [0], color=FEATURE_COLORS[f], lw=2.2, label=FEATURE_LABELS[f])
        for f in FEATURES
    ]
    ref_handles = [
        Line2D([0], [0], color="#333333", lw=1.3, ls="--", label="DFA-state oracle (0.0)"),
        Line2D([0], [0], color="#444444", marker="*", markersize=8.5, ls="None", label="all 100 PCs (full H)"),
        Line2D([0], [0], color="#111111", lw=2.2, ls=":", label="word accuracy (1 − word err)"),
        Line2D([0], [0], color=COL_FULL, lw=2.2, marker="o", markersize=5.5, label="C: full H (100 units)"),
        Line2D([0], [0], color=COL_PCA5, lw=2.2, marker="s", markersize=5.5, label="C: top 5 PCs"),
    ]
    fig.legend(
        handles=feat_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.052),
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
        bbox_to_anchor=(0.50, 0.008),
        ncol=5,
        frameon=False,
        fontsize=9.3,
        handlelength=1.9,
        columnspacing=1.6,
        handletextpad=0.5,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
