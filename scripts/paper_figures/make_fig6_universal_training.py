"""Generate Figure 6 (final synthesis figure): Universal training sequence across all
solved networks in the 2,500-run (DFA x H) sweep, aligned to each run's own solve time
t / t_solve.

Output: paper/figures/fig6_universal_training.jpg
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent / "lib"), str(REPO / "scripts" / "sweep"), str(REPO)]
import make_figs3_4_5_sweep as mf  # noqa: E402
from fig_overlap_check import report_overlaps  # noqa: E402

OUT_FIG = REPO / "paper" / "figures" / "fig6_universal_training.jpg"


def main() -> None:
    d = mf.load()
    RICH = mf.RICH
    rd = json.loads((RICH / "rms_dist.json").read_text(encoding="utf-8"))
    wj = json.loads((RICH / "weight_spectra.json").read_text(encoding="utf-8"))
    sn = np.array(d["snap_steps"], float)
    ev = d["eval_every"]

    tau_grid = np.geomspace(0.02, 2.5, 60)
    log_tau_g = np.log10(tau_grid)

    def interp_to_tau(steps, vals, t_solve):
        m = np.isfinite(vals) & (steps > 0)
        if m.sum() < 2:
            return np.full_like(tau_grid, np.nan)
        lt = np.log10(steps[m] / t_solve)
        return np.interp(log_tau_g, lt, vals[m], left=np.nan, right=np.nan)

    metrics = ["word_acc", "dfa", "trie", "d90", "sv_pr", "dist_diff", "k1_out"]
    runs_solved = [r for r in d["runs"] if r["iters_to_solve"] is not None and r["iters_to_solve"] >= 200]
    loads = np.array([r["dfa_n"] / r["H"] for r in runs_solved], float)
    curves = {m: [] for m in metrics}

    for r in runs_solved:
        ts = float(r["iters_to_solve"])
        key = r["_key"]
        snaps = r["snaps"]
        st = sn[:len(snaps)]

        err_c = np.array(r["err_curve"], float)
        est = np.arange(len(err_c), dtype=float) * ev
        curves["word_acc"].append(interp_to_tau(est[1:], 1.0 - err_c[1:], ts))

        dfa_d = np.array([s["dfa"] for s in snaps], float)
        trie_d = np.array([s["trie"] for s in snaps], float)
        k1_o = np.array([s.get("k1_out", np.nan) for s in snaps], float)
        d90 = np.array([s["d90"] for s in snaps], float)
        sv_pr = np.array([np.nan if v is None else v for v in wj.get(key, {}).get("sv_pr", [])], float)
        dw = np.array(rd.get(key, {}).get("within", []), float)
        db = np.array(rd.get(key, {}).get("between", []), float)
        ddiff = np.maximum(0.0, db - dw)

        norm = lambda a: a / np.nanmax(a) if np.nanmax(a) > 0 else a
        curves["dfa"].append(interp_to_tau(st[1:], dfa_d[1:], ts))
        curves["trie"].append(interp_to_tau(st[1:], trie_d[1:], ts))
        curves["k1_out"].append(interp_to_tau(st[1:], k1_o[1:], ts))
        curves["d90"].append(interp_to_tau(st[1:], norm(d90)[1:], ts))
        curves["sv_pr"].append(interp_to_tau(st[1:len(sv_pr)], norm(sv_pr)[1:], ts))
        curves["dist_diff"].append(interp_to_tau(st[1:len(ddiff)], norm(ddiff)[1:], ts))

    for m in metrics:
        curves[m] = np.array(curves[m], float)

    plt.rcParams.update(mf.RC)
    fig, ax = plt.subplots(figsize=(9.8, 5.4), facecolor="white", layout="constrained")

    plot_order = [
        ("dfa",       None,        "#111111", "-",  2.5, "minimal DFA",                  6),
        ("trie",      None,        "#7B3294", "-",  2.2, "prefix (trie)",                5),
        ("k1_out",    loads > 1.5, "#CB181D", "-",  2.3, "prev 1-back (tight)",          5),
        ("k1_out",    loads < 0.8, "#CB181D", ":",  2.2, "prev 1-back (ample)",          4),
        ("word_acc",  None,        "#555555", "--", 2.0, "word accuracy",                4),
        ("d90",       None,        "#2171B5", "-.", 2.2, "d90 (norm.)",                  4),
        ("sv_pr",     None,        "#1B9E77", "-.", 2.1, "W_hh rank (norm.)",            3),
        ("dist_diff", None,        "#E66101", "-.", 2.2, "d_between − d_within (norm.)", 4),
    ]

    for m, mask, col, ls, lw, lbl, z in plot_order:
        Y = curves[m] if mask is None else curves[m][mask]
        med = np.nanmedian(Y, 0)
        q25, q75 = np.nanpercentile(Y, 25, 0), np.nanpercentile(Y, 75, 0)
        ax.plot(tau_grid, med, color=col, ls=ls, lw=lw, zorder=z)
        ax.fill_between(tau_grid, q25, q75, color=col, alpha=0.07, lw=0, zorder=1)

    ax.axvline(1.0, color="#444444", ls=":", lw=1.3, alpha=0.8)
    ax.text(1.04, 0.04, "solved\n(t = t_solve)", fontsize=8.8, color="#444444", va="bottom")

    ax.set_xscale("log")
    ax.set_xlim(0.025, 2.5)
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    ax.set_xticklabels(["0.05×", "0.1×", "0.25×", "0.5×", "1×\n(solve)", "2×"])
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("normalized training time  (t / t_solve)", fontsize=11)
    ax.set_ylabel("accuracy / normalized metric  (median ± IQR)", fontsize=11)
    ax.set_title(f"Universal training sequence across all {len(runs_solved):,} solved networks",
                 fontsize=12, fontweight="bold", pad=44)
    ax.grid(True, alpha=0.22)

    r1 = [Line2D([0], [0], color=col, ls=ls, lw=lw, label=lbl) for _, _, col, ls, lw, lbl, _ in plot_order[:4]]
    r2 = [Line2D([0], [0], color=col, ls=ls, lw=lw, label=lbl) for _, _, col, ls, lw, lbl, _ in plot_order[4:]]
    interleaved = [h for pair in zip(r1, r2) for h in pair]
    ax.legend(handles=interleaved, loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=4,
              frameon=False, fontsize=8.8, handlelength=2.3, columnspacing=1.2, borderaxespad=0.15)

    report_overlaps(fig)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG} ({len(runs_solved)} runs)")


if __name__ == "__main__":
    main()
