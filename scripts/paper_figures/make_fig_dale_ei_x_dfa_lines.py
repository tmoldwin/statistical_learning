"""Clean 2x3 line-plot summary of the 2D DFA/H x Dale's-law E/I ratio sweep.

Top row (vs. % Excitatory):
  A. Overall task capacity (% of all 40 DFA tasks solved: ever >=97% and tight <=3%)
  B. Learning time on matched solvable vocabularies (DFA 10..40, solved across 30%-90% E)
  C. Single-unit DFA selectivity on matched vocabularies (E = red, I = blue, ReLU = dashed)

Bottom row (vs. DFA / H, matching Figure 3):
  D. Learning time (log10 steps) for 30%, 50%, 80%, 100% E + unconstrained ReLU
  E. Mean E-unit DFA selectivity (SI_E) + unconstrained ReLU
  F. Intrinsic dimensionality (d90) + unconstrained ReLU

Output: paper/figures/dale/fig_dale_ei_x_dfa_h<H>_lines.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--H", type=int, default=50)
    a = ap.parse_args()

    H = a.H
    src = REPO / "experiments" / f"dale_ei_x_dfa_h{H}" / "results.json"
    out = REPO / "paper" / "figures" / "dale" / f"fig_dale_ei_x_dfa_h{H}_lines.jpg"
    data = json.loads(src.read_text(encoding="utf-8"))
    rows = data["dale"]
    relu_rows = data["relu"]

    e_fracs = sorted({r["e_frac"] for r in rows})
    xs_e = np.array([int(round(ef * 100)) for ef in e_fracs])
    dfa_sizes = sorted({r["dfa_n"] for r in rows})
    xs_d = np.array([100.0 * d / H for d in dfa_sizes])

    # Matched solvable subset for apples-to-apples E/I comparison (DFA 10..40)
    matched_dfas = [10, 20, 30, 40]
    pct_lo, pct_hi = int(round(100 * matched_dfas[0] / H)), int(round(100 * matched_dfas[-1] / H))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 3, figsize=(13.4, 7.6), facecolor="white", layout="constrained")

    # ---- Panel A: Overall task capacity across all 40 runs per E% ----
    ax = axs[0, 0]
    ever = [100.0 * np.mean([r["solved"] for r in rows if abs(r["e_frac"] - ef) < 1e-6]) for ef in e_fracs]
    tight = [100.0 * np.mean([r["tight_solved"] for r in rows if abs(r["e_frac"] - ef) < 1e-6]) for ef in e_fracs]
    relu_ever = 100.0 * np.mean([r["solved"] for r in relu_rows])
    relu_tight = 100.0 * np.mean([r["tight_solved"] for r in relu_rows])
    ax.plot(xs_e, ever, "-o", color="#111111", lw=2.2, ms=5.5, label="ever ≥ 97% acc")
    ax.plot(xs_e, tight, "-s", color="#2B8CBE", lw=2.2, ms=5.5, label="tight (final ≤ 3% err)")
    ax.axhline(relu_tight, color="#666666", ls="--", lw=1.4, label=f"ReLU tight ({relu_tight:.0f}%)")
    ax.set_xticks(xs_e); ax.set_xlim(5, 105); ax.set_ylim(-4, 108)
    ax.set_xlabel(f"% Excitatory (H = {H})"); ax.set_ylabel("tasks solved across all DFAs (%)")
    ax.set_title("A. Overall capacity across DFA/H", fontweight="bold", loc="left")
    ax.grid(True, alpha=0.22); ax.legend(frameon=False, loc="lower center", fontsize=8.4)

    # Helper for matched-subset aggregation vs E%
    def agg_matched(key: str, mode: str = "tight"):
        means, sems = [], []
        for ef in e_fracs:
            sub = [r for r in rows if abs(r["e_frac"] - ef) < 1e-6 and r["dfa_n"] in matched_dfas]
            if mode == "log_iters":
                vals = np.array([np.log10(r["iters_to_solve"]) for r in sub if r["solved"] and r["iters_to_solve"]], float)
            else:
                vals = np.array([r.get(key, np.nan) for r in sub if r["tight_solved"]], float)
                vals = vals[np.isfinite(vals)]
            # Require at least 12/16 solved runs (75%) to avoid survivorship bias from DFA=10-only ratios
            if len(vals) < 12:
                means.append(np.nan); sems.append(np.nan)
            else:
                means.append(float(np.mean(vals)))
                sems.append(float(np.std(vals) / np.sqrt(len(vals))))
        return np.array(means), np.array(sems)

    # ---- Panel B: Learning speed on matched solvable subset ----
    ax = axs[0, 1]
    m_it, s_it = agg_matched("", mode="log_iters")
    ax.errorbar(xs_e, m_it, s_it, fmt="-o", color="#111111", lw=2.2, ms=5.5, capsize=3, label="Dale (solved)")
    relu_it = np.mean([np.log10(r["iters_to_solve"]) for r in relu_rows
                       if r["dfa_n"] in matched_dfas and r["solved"] and r["iters_to_solve"]])
    ax.axhline(relu_it, color="#666666", ls="--", lw=1.4, label="unconstr. ReLU")
    ax.set_xticks(xs_e); ax.set_xlim(5, 105)
    ax.set_xlabel(f"% Excitatory (H = {H})"); ax.set_ylabel("log10(steps to solve)")
    ax.set_title(f"B. Learning speed (DFA {pct_lo}–{pct_hi}% H)", fontweight="bold", loc="left")
    ax.grid(True, alpha=0.22); ax.legend(frameon=False, loc="upper right", fontsize=8.4)

    # ---- Panel C: E vs I selectivity on matched solvable subset ----
    ax = axs[0, 2]
    m_e, s_e = agg_matched("si_dfa_e_1")
    m_i, s_i = agg_matched("si_dfa_i_1")
    m_e0, _ = agg_matched("si_dfa_0")
    ax.errorbar(xs_e, m_e, s_e, fmt="-o", color="#D62728", lw=2.2, ms=5.5, capsize=3, label="Dale E (trained)")
    ax.errorbar(xs_e, m_i, s_i, fmt="-s", color="#2B8CBE", lw=2.2, ms=5.5, capsize=3, label="Dale I (trained)")
    ax.plot(xs_e, m_e0, ":^", color="#888888", lw=1.4, ms=4.5, label="Dale (init)")
    relu_si1 = np.mean([r["si_dfa_1"] for r in relu_rows if r["dfa_n"] in matched_dfas and r["tight_solved"]])
    relu_si0 = np.mean([r["si_dfa_0"] for r in relu_rows if r["dfa_n"] in matched_dfas and r["tight_solved"]])
    ax.axhline(relu_si1, color="#222222", ls="--", lw=1.5, label=f"ReLU trained ({relu_si1:.2f})")
    ax.axhline(relu_si0, color="#222222", ls=":", lw=1.5, label=f"ReLU init ({relu_si0:.2f})")
    ax.set_xticks(xs_e); ax.set_xlim(5, 105); ax.set_ylim(0.35, 0.92)
    ax.set_xlabel(f"% Excitatory (H = {H})"); ax.set_ylabel("mean DFA-state SI")
    ax.set_title(f"C. E vs. I selectivity (DFA {pct_lo}–{pct_hi}% H)", fontweight="bold", loc="left")
    ax.grid(True, alpha=0.22); ax.legend(frameon=False, loc="lower left", fontsize=7.6, ncol=2, columnspacing=0.8)

    # ---- Bottom row: Scaling vs DFA/H for representative E/I ratios + ReLU ----
    ei_styles = [
        (0.3,  "30% E",  "#2B8CBE", "-^"),
        (0.5,  "50% E",  "#7B3294", "-s"),
        (0.8,  "80% E",  "#D62728", "-o"),
        (1.0,  "100% E", "#E69F00", "-d"),
        (None, "ReLU",   "#222222", "--x"),
    ]

    def series_vs_dfa(ef: float | None, key: str, mode: str = "tight"):
        src_rows = relu_rows if ef is None else [r for r in rows if abs(r["e_frac"] - ef) < 1e-6]
        means, sems = [], []
        for d in dfa_sizes:
            sub = [r for r in src_rows if r["dfa_n"] == d]
            if mode == "log_iters":
                vals = np.array([np.log10(r["iters_to_solve"]) for r in sub if r["solved"] and r["iters_to_solve"]], float)
            else:
                k = {"si_dfa_e_1": "si_dfa_1", "d90": "d90"}.get(key, key) if ef is None else key
                vals = np.array([r.get(k, np.nan) for r in sub if r["tight_solved"]], float)
                vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                means.append(np.nan); sems.append(np.nan)
            else:
                means.append(float(np.mean(vals)))
                sems.append(float(np.std(vals) / np.sqrt(len(vals))))
        return np.array(means), np.array(sems)

    bot_panels = [
        (axs[1, 0], "",           "log_iters", "D. Learning time vs. task size",    "log10(steps to solve)", (2.85, 4.45)),
        (axs[1, 1], "si_dfa_e_1", "tight",     "E. E-unit selectivity vs. task size", "mean SI_E (ReLU: all)", (0.65, 0.92)),
        (axs[1, 2], "d90",        "tight",     "F. Dimensionality vs. task size",   "d90 (PCs)",             (3.0, 21.0)),
    ]
    for ax, key, mode, title, ylabel, ylim in bot_panels:
        for ef, lbl, col, fmt in ei_styles:
            m, s = series_vs_dfa(ef, key, mode)
            lw = 2.3 if ef in (0.8, None) else 1.8
            ax.errorbar(xs_d, m, s, fmt=fmt, color=col, lw=lw, ms=5.0, capsize=2.5, label=lbl)
        if key == "si_dfa_e_1":
            m0, s0 = series_vs_dfa(None, "si_dfa_0", "tight")
            ax.errorbar(xs_d, m0, s0, fmt=":o", color="#666666", lw=1.6, ms=4.0, capsize=2.0, label="ReLU init")
            ax.legend(frameon=False, loc="lower right", fontsize=8.0, ncol=2)
        ax.axvline(100.0, color="#888888", ls=":", lw=1.2)
        ax.set_xlabel(f"minimal DFA states (% of H = {H})")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontweight="bold", loc="left")
        ax.grid(True, alpha=0.22)

    axs[1, 0].legend(frameon=False, loc="lower right", fontsize=8.4, ncol=2)

    fig.suptitle(
        f"H = {H}: Dale's-law E/I ratio summary (top) and scaling vs. DFA / H (bottom, 4 vocabs/DFA)",
        fontsize=11.4, fontweight="bold",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
