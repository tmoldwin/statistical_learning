"""Paired (init -> trained) DFA-state selectivity plots across E/I ratios,
with separate panels for Dale E units, Dale I units, and unconstrained ReLU.

Colors encode E/I ratio (% Excitatory).

Outputs:
  paper/figures/dale/fig_dale_ei_paired_h50.jpg
  paper/figures/dale/fig_dale_ei_paired_50dfa.jpg
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def make_paired(src: Path, out: Path, title_prefix: str, use_tight: bool = True) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    dale_all = data["dale"]
    relu_all = data["relu"]

    key_sol = "tight_solved" if use_tight else "solved"
    dale = [r for r in dale_all if r.get(key_sol) and r.get("finite", True)]
    relu = [r for r in relu_all if r.get(key_sol) and r.get("finite", True)]

    def get_pair(r: dict, kind: str) -> tuple[float, float]:
        if kind == "e":
            s1 = r.get("si_dfa_e_1", np.nan)
            s0 = r.get("si_dfa_e_0", s1 - r.get("dsi_dfa_e", np.nan))
            return float(s0), float(s1)
        if kind == "i":
            s1 = r.get("si_dfa_i_1", np.nan)
            s0 = r.get("si_dfa_i_0", s1 - r.get("dsi_dfa_i", np.nan))
            return float(s0), float(s1)
        return float(r.get("si_dfa_0", np.nan)), float(r.get("si_dfa_1", np.nan))

    e_fracs = sorted({r["e_frac"] for r in dale})
    cmap = plt.get_cmap("plasma")
    norm = Normalize(vmin=10, vmax=100)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.2,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(1, 3, figsize=(11.2, 4.2), sharey=True, facecolor="white", layout="constrained")
    rng = np.random.default_rng(0)

    # Panel A (Dale E) & Panel B (Dale I)
    for ax, kind, ptitle in [
        (axs[0], "e", "A. Dale E units"),
        (axs[1], "i", "B. Dale I units"),
    ]:
        all_0, all_1 = [], []
        for ef in e_fracs:
            pct = int(round(ef * 100))
            col = cmap(norm(pct))
            sub = [r for r in dale if abs(r["e_frac"] - ef) < 1e-6]
            pairs = [get_pair(r, kind) for r in sub]
            pairs = [(a, b) for a, b in pairs if np.isfinite(a) and np.isfinite(b)]
            if not pairs:
                continue
            for a, b in pairs:
                jit = rng.uniform(-0.04, 0.04)
                ax.plot([0 + jit, 1 + jit], [a, b], color=col, alpha=0.22, lw=1.0, zorder=1)
                all_0.append(a); all_1.append(b)
            m0, m1 = float(np.mean([p[0] for p in pairs])), float(np.mean([p[1] for p in pairs]))
            ax.plot([0, 1], [m0, m1], color=col, lw=2.5, marker="o", ms=5.5,
                    markeredgecolor="#222222", markeredgewidth=0.5, zorder=4)
        if all_0:
            g0, g1 = float(np.mean(all_0)), float(np.mean(all_1))
            ax.text(0.5, 0.04, f"mean: {g0:.2f} → {g1:.2f}  (Δ = {g1 - g0:+.2f})",
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=8.8,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#DDDDDD", alpha=0.92))
        ax.set_title(ptitle, fontweight="bold", loc="left")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["init", "trained"])
        ax.set_xlim(-0.22, 1.22); ax.grid(True, axis="y", alpha=0.22)

    # Panel C: Unconstrained ReLU
    ax = axs[2]
    r_pairs = [get_pair(r, "relu") for r in relu]
    r_pairs = [(a, b) for a, b in r_pairs if np.isfinite(a) and np.isfinite(b)]
    for a, b in r_pairs:
        jit = rng.uniform(-0.04, 0.04)
        ax.plot([0 + jit, 1 + jit], [a, b], color="#333333", alpha=0.28, lw=1.1, zorder=1)
    if r_pairs:
        r0, r1 = float(np.mean([p[0] for p in r_pairs])), float(np.mean([p[1] for p in r_pairs]))
        ax.plot([0, 1], [r0, r1], color="#111111", lw=2.8, marker="o", ms=6.2,
                markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        ax.text(0.5, 0.04, f"mean: {r0:.2f} → {r1:.2f}  (Δ = {r1 - r0:+.2f})",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8.8,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#DDDDDD", alpha=0.92))
    ax.set_title(f"C. Unconstrained ReLU (n={len(r_pairs)})", fontweight="bold", loc="left")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["init", "trained"])
    ax.set_xlim(-0.22, 1.22); ax.grid(True, axis="y", alpha=0.22)

    axs[0].set_ylabel("mean DFA-state selectivity (SI)")
    axs[0].set_ylim(0.22, 0.96)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axs[:2], location="bottom", fraction=0.055, pad=0.06, aspect=34)
    cb.set_label("% Excitatory (E)   [thin = individual runs, bold = E/I ratio mean]", fontsize=9.2)
    cb.set_ticks([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])

    fig.suptitle(f"{title_prefix}: Paired init → trained DFA selectivity across E/I ratios",
                 fontsize=11.4, fontweight="bold")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {out} (Dale n={len(dale)}, ReLU n={len(relu)})")


def main() -> None:
    make_paired(
        REPO / "experiments" / "dale_ei_50dfa" / "results.json",
        REPO / "paper" / "figures" / "dale" / "fig_dale_ei_paired_50dfa.jpg",
        "50-DFA vocabularies (H = 80, n = 10)",
        use_tight=True,
    )
    make_paired(
        REPO / "experiments" / "dale_ei_x_dfa_h50" / "results.json",
        REPO / "paper" / "figures" / "dale" / "fig_dale_ei_paired_h50.jpg",
        "DFA 10–100 sweep (H = 50)",
        use_tight=True,
    )


if __name__ == "__main__":
    main()
