"""Single-step cosine geometry over the 100x100 (DFA x H) sweep: within-DFA-state, between-state, and their
difference. Each metric: (H, DFA) heatmap on top, one line per DFA size vs H below (red dot: H = DFA)."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]), str(HERE.parents[2])]
import plot_100x100_rich as P  # noqa: E402
from fig_overlap_check import report_overlaps  # noqa: E402

OUT = P.FIG_DIR / "fig_cosine_within_between.jpg"
SPEC = [("cos_within", "Within DFA state", "cosine, same DFA state (different prefixes)", "YlGnBu", 0.0, 1.0),
        ("cos_between", "Between DFA states", "cosine, different DFA states", "RdBu_r", -0.3, 0.3),
        ("cos_delta", "Within − between", "Δcos (within − between)", "YlGnBu", 0.0, 1.2)]


def main():
    d = P.load(); A = P.arrays(d); runs = A["runs"]
    plt.rcParams.update(P.RC)
    fig, axs = plt.subplots(3, 3, figsize=(17, 15.5), facecolor="white", layout="constrained")
    for c, (key, title, ylab, cmap, lo, hi) in enumerate(SPEC):
        P.heat(fig, axs[0, c], d, P.make_grid(d, lambda r, k=key: P.F(r, k)), cmap, lo, hi, title, "ABC"[c])
        ax = axs[1, c]
        P.band_curves(ax, A, np.array([P.F(r, key) for r in runs]), fig=fig)
        ax.axhline(0, color="#666", lw=0.8)
        ax.set_ylabel(ylab); ax.set_title("red dot: H = DFA on each line", fontsize=9, color=P.DIAG)
        P.label(ax, "DEF"[c], x=-0.2)
        ax = axs[2, c]
        sn = lambda n: np.maximum(np.array(d["snap_steps"][:n]), 30)
        P.dfa_lines(ax, A, lambda r, k=key: [s_[k] for s_ in r["snaps"]], sn)
        ax.axhline(0, color="#666", lw=0.8)
        ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_xlabel("training iteration")
        ax.set_ylabel(ylab); ax.grid(True, alpha=0.22); P.label(ax, "GHI"[c], x=-0.2)
        P.dfa_cbar(fig, ax)
    report_overlaps(fig)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    print("Saved", OUT)


if __name__ == "__main__":
    main()
