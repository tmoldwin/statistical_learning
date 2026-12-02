"""Generate Figure 5 (v10) for the 50 mixed-length English vocabularies showing both DFA-state and Trie-state axes.

Row 1 (A-D):   Learning steps, val CE, word error, PC variance spectra indexed/colored by DFA states.
Row 2 (A'-D'): Same four panels indexed/colored by Trie states (highlighting the r = 0.95 confound).
Row 3 (E):     Representative 100-step hidden-unit activity rasters (labeled with DFA, Trie, and <|r|>).
Row 4 (F-G):   Minimal-DFA cosine geometry (within, between, delta) and unit correlation <|r|> vs DFA states.
Row 5 (F'-G'): Same four panels plotted vs Trie states.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import generate_fig5_clean as g5  # noqa: E402

OUT_PATH = REPO / "paper" / "figures" / "compare" / "fig_mixed_scaling_and_geom_v10.jpg"
COL_DFA = "#0072B2"
COL_TRIE = "#332288"


def count_trie_states(words: list[str]) -> int:
    return len({w[:i] for w in words for i in range(1, len(w) + 1)})


def main() -> None:
    runs = list(g5.vmd.iter_runs())
    g5.ensure_checkpoints(runs)

    records = []
    for r in runs:
        rid = f"r{int(r['run_id']):02d}"
        words = list(r["words"])
        npz = np.load(g5.CKPT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
        n_dfa, hs_tf, labels = g5.teacher_forced_rollout(npz, words)
        n_trie = count_trie_states(words)
        cond_h, cond_labels = g5.condense_by_prefix(hs_tf, labels)
        within_cos, between_cos = g5.within_between_cosine(cond_h, cond_labels)

        hs_cl = g5.closed_loop_rollout(npz, n_steps=600, burn=100, seed=7)
        Xc = hs_cl - hs_cl.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
        ev = sv ** 2
        evr = 100.0 * ev / np.sum(ev) if np.sum(ev) > 0 else np.zeros_like(ev)

        m_it = np.asarray(npz["metric_iterations"], dtype=float)
        m_val = np.asarray(npz["metric_val_ce"], dtype=float)
        m_err = np.asarray(npz["metric_word_error_frac"], dtype=float)
        hits = np.where(m_err <= 0.03)[0]
        stop_it = float(m_it[hits[0]]) if len(hits) else float(m_it[-1])

        records.append({
            "rid": rid, "dfa": n_dfa, "trie": n_trie, "stop_it": stop_it,
            "m_it": m_it, "m_val": m_val, "m_err": m_err,
            "evr": evr[:20], "raster_h": hs_cl[:100],
            "unit_corr": g5.mean_abs_unit_corr(hs_cl),
            "within_dfa": within_cos["dfa"], "between_dfa": between_cos["dfa"],
        })

    records.sort(key=lambda d: d["dfa"])
    dfas = np.array([d["dfa"] for d in records], dtype=float)
    tries = np.array([d["trie"] for d in records], dtype=float)
    log_it = np.log10(np.array([d["stop_it"] for d in records], dtype=float))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.linewidth": 0.9,
        "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
        "axes.labelsize": 9.4, "axes.spines.top": False, "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(15.4, 15.6), facecolor="white")
    gs_r1 = gridspec.GridSpec(1, 4, left=0.055, right=0.922, top=0.968, bottom=0.812, wspace=0.30)
    gs_r2 = gridspec.GridSpec(1, 4, left=0.055, right=0.922, top=0.768, bottom=0.612, wspace=0.30)
    gs_r3 = gridspec.GridSpec(1, 4, left=0.055, right=0.922, top=0.555, bottom=0.432, wspace=0.14)
    gs_r4 = gridspec.GridSpec(1, 4, left=0.055, right=0.922, top=0.368, bottom=0.212, wspace=0.30)
    gs_r5 = gridspec.GridSpec(1, 4, left=0.055, right=0.922, top=0.168, bottom=0.032, wspace=0.30)

    def add_letter(ax, ch):
        ax.text(-0.18, 1.07, ch, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="bottom", ha="left")

    # ---- Rows 1 & 2: Learning speed, val CE, word error, PC variance (by DFA, then by Trie) ----
    pcs = np.arange(1, 21)
    row_specs = [
        (gs_r1, dfas, "DFA states", "viridis", (2, 52), ["A", "B", "C", "D"], [0.936, 0.812, 0.011, 0.156]),
        (gs_r2, tries, "Trie states", "plasma", (0, 102), ["A'", "B'", "C'", "D'"], [0.936, 0.612, 0.011, 0.156]),
    ]
    axA_ref = None
    for gs_row, xvals, xlabel, cmap_name, xlim, letters, cb_rect in row_specs:
        cmap = plt.get_cmap(cmap_name)
        norm = Normalize(vmin=float(xvals.min()), vmax=float(xvals.max()))
        order = np.argsort(xvals)

        ax0 = fig.add_subplot(gs_row[0, 0])
        if axA_ref is None:
            axA_ref = ax0
        ax0.scatter(xvals, log_it, s=24, color="#555555", alpha=0.82, edgecolors="white", linewidths=0.35, zorder=3)
        xs_s, ys_s, r2_it = g5.fit_smooth_curve(xvals, log_it, kind="sigmoid")
        if xs_s is not None:
            ax0.plot(xs_s, ys_s, color="#111111", lw=2.0, zorder=4)
        ax0.text(0.06, 0.89, f"$R^2$ = {r2_it:.2f}", transform=ax0.transAxes, fontsize=9.6)
        ax0.set_xlabel(xlabel); ax0.set_ylabel("log10 iters to 3% err")
        ax0.set_xlim(xlim); ax0.grid(True, alpha=0.25); add_letter(ax0, letters[0])

        ax1 = fig.add_subplot(gs_row[0, 1])
        for idx in order:
            d = records[idx]
            ax1.plot(d["m_it"], d["m_val"], color=cmap(norm(xvals[idx])), lw=1.2, alpha=0.85)
        ax1.set_xlabel("iteration"); ax1.set_ylabel("val CE / char")
        ax1.set_xlim(0, 31000); ax1.set_ylim(0, 3.6); ax1.grid(True, alpha=0.25); add_letter(ax1, letters[1])

        ax2 = fig.add_subplot(gs_row[0, 2])
        for idx in order:
            d = records[idx]
            ax2.plot(d["m_it"], d["m_err"], color=cmap(norm(xvals[idx])), lw=1.2, alpha=0.85)
        ax2.axhline(0.03, color="#333333", ls="--", lw=1.0, alpha=0.8)
        ax2.set_xlabel("iteration"); ax2.set_ylabel("word error")
        ax2.set_xlim(0, 31000); ax2.set_ylim(-0.02, 1.04); ax2.grid(True, alpha=0.25); add_letter(ax2, letters[2])

        ax3 = fig.add_subplot(gs_row[0, 3])
        for idx in order:
            d = records[idx]
            ax3.plot(pcs, d["evr"], color=cmap(norm(xvals[idx])), lw=1.3, alpha=0.85)
        ax3.set_xlabel("PC index"); ax3.set_ylabel("% PC variance")
        ax3.set_xlim(1, 20); ax3.set_ylim(0, 54); ax3.grid(True, alpha=0.25); add_letter(ax3, letters[3])

        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes(cb_rect))
        cb.set_label(xlabel, fontsize=9.2)

    # ---- Row 3 (E): Representative rasters ----
    targets = [4, 15, 27, 49]
    raster_recs = [min(records, key=lambda d: abs(d["dfa"] - t)) for t in targets]
    posA = axA_ref.get_position()
    fig.text(posA.x0 - 0.18 * posA.width, 0.563, "E", fontsize=13.5, fontweight="bold", va="bottom", ha="left")
    for col, d in enumerate(raster_recs):
        axE = fig.add_subplot(gs_r3[0, col])
        h = d["raster_h"]
        order = leaves_list(linkage(h.T, method="average", metric="euclidean"))
        axE.imshow(h[:, order].T, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        axE.set_xticks([]); axE.set_yticks([])
        for sp in axE.spines.values():
            sp.set_visible(False)
        axE.set_xlabel(f"DFA={d['dfa']}, Trie={d['trie']}   $\\langle |r| \\rangle$={d['unit_corr']:.2f}", fontsize=9.5, labelpad=5)

    # ---- Rows 4 & 5: Minimal DFA cosine geometry + unit correlation <|r|> vs DFA, then vs Trie ----
    y_within = np.array([d["within_dfa"] for d in records])
    y_between = np.array([d["between_dfa"] for d in records])
    y_delta = y_within - y_between
    y_corr = np.array([d["unit_corr"] for d in records])

    bot_rows = [
        (gs_r4, dfas, "DFA states", (2, 52), COL_DFA, "F", "G"),
        (gs_r5, tries, "Trie states", (0, 102), COL_TRIE, "F'", "G'"),
    ]
    for gs_row, xvals, xlabel, xlim, col_c, lblF, lblG in bot_rows:
        specs = [
            (lblF, "within-DFA cosine", y_within, "poly2", (0.50, 1.02), col_c),
            (None, "between-DFA cosine", y_between, "log", (-0.42, 0.12), col_c),
            (None, "Δ cosine (within − between)", y_delta, "poly2", (0.50, 1.30), col_c),
            (lblG, "mean unit correlation $\\langle |r| \\rangle$", y_corr, "poly2", (0.15, 0.46), "#333333"),
        ]
        for col, (lbl, ylab, y, kind, ylim, color) in enumerate(specs):
            ax = fig.add_subplot(gs_row[0, col])
            mask = np.isfinite(y)
            ax.scatter(xvals[mask], y[mask], s=26, color=color, alpha=0.82, edgecolors="white", linewidths=0.35, zorder=3)
            xs_f, ys_f, _ = g5.fit_smooth_curve(xvals[mask], y[mask], kind=kind)
            if xs_f is not None:
                ax.plot(xs_f, ys_f, color=color, lw=2.1, zorder=4)
            if col == 1:
                ax.axhline(0.0, color="#666666", ls=":", lw=1.0)
            ax.set_xlabel(xlabel); ax.set_ylabel(ylab)
            ax.set_xlim(xlim); ax.set_ylim(ylim); ax.grid(True, alpha=0.25)
            if lbl:
                add_letter(ax, lbl)

    fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_PATH)


if __name__ == "__main__":
    main()
