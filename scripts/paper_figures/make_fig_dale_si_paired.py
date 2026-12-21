"""Paired before/after single-unit selectivity (DFA state) split by E (80%) and I (20%) units.

Output: paper/figures/dale/fig_dale_si_paired.jpg
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "paper_figures" / "lib")]
from probe_utils import BURN, N_PROBE, build_stream_with_word_meta  # noqa: E402

RICH = REPO / "experiments" / "dale_paper" / "sgd_2d_100x100_rich"
OUT = REPO / "paper" / "figures" / "dale" / "fig_dale_si_paired.jpg"


def unit_si_vec(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    states = np.unique(y)
    K = len(states)
    if K < 2:
        return np.full(X.shape[1], np.nan)
    means = np.vstack([X[y == s].mean(axis=0) for s in states])
    rmax = means.max(axis=0)
    rrest = (means.sum(axis=0) - rmax) / (K - 1)
    denom = rmax + rrest
    out = np.full(X.shape[1], np.nan)
    ok = denom > 1e-8
    out[ok] = (rmax[ok] - rrest[ok]) / denom[ok]
    return out


def eval_one(job):
    dfa_n, H, Wxh0, Whh0, bh0, Wxh1, Whh1, bh1, st = job
    seq, L, y_dfa = st
    n_e = int(round(0.8 * H))
    res = [dfa_n, H]
    for Wxh, Whh, bh in ((Wxh0, Whh0, bh0), (Wxh1, Whh1, bh1)):
        h = np.zeros(H, dtype=np.float64)
        X = np.empty((L - BURN, H), dtype=np.float64)
        for t in range(L):
            h = np.maximum(0.0, Wxh[:, seq[t]] + Whh @ h + bh)
            if t >= BURN:
                X[t - BURN] = h
        if not np.isfinite(X).all():
            return None
        sv = unit_si_vec(X, y_dfa)
        res.append(float(np.nanmean(sv[:n_e])))
        res.append(float(np.nanmean(sv[n_e:])) if n_e < H else float("nan"))
    return res


def main() -> None:
    t0 = time.perf_counter()
    ph = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}
    streams = {}
    for vid, v in vocabs.items():
        lab, *_ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + vid)
        c2i = {c: i for i, c in enumerate(v["chars"])}
        seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
        L = len(seq) - 1
        _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
        streams[vid] = (seq, L, y_dfa)

    jobs = []
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        cand = [(i, r) for i, r in enumerate(rr)
                if r["iters_to_solve"] is not None and (r.get("err_curve") or [1])[-1] <= 0.03]
        for i, r in cand:
            H = r["H"]
            V = len(vocabs[r["vid"]]["chars"])
            jobs.append((
                r["dfa_n"], H,
                w["Wxh"][0, i, :H, :V].astype(np.float64),
                w["Whh"][0, i, :H, :H].astype(np.float64),
                w["bh"][0, i, :H].astype(np.float64),
                w["Wxh"][-1, i, :H, :V].astype(np.float64),
                w["Whh"][-1, i, :H, :H].astype(np.float64),
                w["bh"][-1, i, :H].astype(np.float64),
                streams[r["vid"]],
            ))
    print(f"Evaluating E/I SI on {len(jobs)} tightly-solved runs...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows = [r for r in ex.map(eval_one, jobs, chunksize=8) if r is not None]
    arr = np.array(rows, float)
    arr = arr[np.argsort(arr[:, 0])]
    dfas = arr[:, 0]
    e0, i0, e1, i1 = arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.2,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.6), facecolor="white", layout="constrained")
    norm = matplotlib.colors.Normalize(4, 100)
    cmap = plt.get_cmap("viridis")

    for row_i, (name, u, t, lb_a, lb_b) in enumerate([
        ("E units (80%, readout)", e0, e1, "A", "B"),
        ("I units (20%, hidden)",  i0, i1, "C", "D"),
    ]):
        m = np.isfinite(u) & np.isfinite(t)
        dm, um, tm = dfas[m], u[m], t[m]
        ax1, ax2 = axs[row_i]
        for dv, ui, ti in zip(dm, um, tm):
            ax1.plot([0, 1], [ui, ti], color=cmap(norm(dv)), lw=0.6, alpha=0.22)
        ax1.set_xticks([0, 1]); ax1.set_xticklabels(["untrained\n(init)", "trained\n(final)"])
        ax1.set_xlim(-0.15, 1.15); ax1.set_ylim(0.15, 1.0)
        ax1.set_ylabel("mean single-unit SI (DFA state)")
        ax1.set_title(f"{lb_a}. {name}: before vs. after ({m.sum():,} runs)", fontweight="bold")
        ax1.grid(True, axis="y", alpha=0.22)

        sc = ax2.scatter(um, tm, c=dm, cmap=cmap, norm=norm, s=14, alpha=0.65, edgecolors="none")
        ax2.plot([0.15, 1.0], [0.15, 1.0], "--", color="#555555", lw=1.3, label="no change (y = x)")
        ax2.set_xlim(0.15, 0.85); ax2.set_ylim(0.15, 1.0)
        ax2.set_xlabel("untrained SI (init)"); ax2.set_ylabel("trained SI (final)")
        ax2.set_title(f"{lb_b}. {name}: trained vs. untrained", fontweight="bold")
        ax2.grid(True, alpha=0.22); ax2.legend(frameon=False, loc="lower right")
        print(f"{name}: n={m.sum()}, trained>untrained: {(tm>um).sum()}/{m.sum()} "
              f"({100*(tm>um).mean():.1f}%), mean dSI={(tm-um).mean():+.3f}, median={(np.median(tm-um)):+.3f}")

    cb = fig.colorbar(sc, ax=axs.ravel().tolist(), fraction=0.032, pad=0.03)
    cb.set_label("minimal DFA states", fontsize=10.5)

    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
