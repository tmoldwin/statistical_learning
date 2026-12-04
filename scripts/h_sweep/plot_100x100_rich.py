"""Figures 4 and 5 from the rich 100x100 (DFA x H) artificial sweep; each metric is shown as a
(H, DFA) heatmap paired with curves vs. capacity load DFA / H.

  Fig 4  fig_capacity_dfa_h.jpg        learning time, dimensionality, unit corr, DFA-state cosine
  Fig 5  fig_trie_lookback_dfa_h.jpg   1-4 back forgetting, same/prev-word, trie + word readout,
                                       learning trajectories at tight vs. ample H

Usage: python scripts/h_sweep/plot_100x100_rich.py [--fig 4 5]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
from fig_overlap_check import report_overlaps  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
FIG_DIR = REPO / "paper" / "figures" / "compare"
OUT4 = FIG_DIR / "fig_capacity_dfa_h.jpg"           # learning time, dimensionality, cosine
OUT5 = FIG_DIR / "fig_trie_lookback_dfa_h.jpg"      # tries, lookback, forgetting, word readout

RC = {"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
DIAG = "#FF3B30"
K_COLS = {1: "#A6D96A", 2: "#1A9850", 3: "#2C7FB8", 4: "#253494"}


def load() -> dict:
    # completed buckets (+ partial dumps of a running bucket, dropped below)
    from run_100x100_rich_gpu import SNAP_STEPS, EVAL_EVERY  # noqa
    sip = RICH / "unit_si.json"
    si = json.loads(sip.read_text(encoding="utf-8")) if sip.exists() else {}
    ccp = RICH / "centered_cos.json"                 # mean-centred cosines (override raw ones)
    cc = json.loads(ccp.read_text(encoding="utf-8")) if ccp.exists() else {}
    runs = []
    for b in sorted(RICH.glob("bucket_*.json")) + sorted(RICH.glob("partial_bucket_*.json")):
        try:
            rr = json.loads(b.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        bi = b.stem.split("_")[-1]
        for i, r in enumerate(rr):
            r.setdefault("final", {})
            if r.get("final") is not None:
                r["final"].update(si.get(f"{bi}:{i}", {}))
            c = cc.get(f"{bi}:{i}")
            if c:
                for k, src in (("cos_within", "within"), ("cos_between", "between"), ("cos_delta", "delta")):
                    for sn_, v in zip(r["snaps"], c[src]):
                        sn_[k] = v
                    r["final"][k] = c[src][-1]
        runs += rr
    ph = json.loads((REPO / "experiments/sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    op = RICH / "oracles.json"
    steps = sorted({r.get("partial_step", 25000) for r in runs})
    n_all = len(runs)
    # don't average still-training runs with finished ones in the same (DFA, H) cell
    runs = [r for r in runs if "partial_step" not in r]          # still-training runs are not shown
    return {"dfa_targets": ph["dfa_targets"], "h_values": ph["h_values"], "snap_steps": SNAP_STEPS,
            "eval_every": EVAL_EVERY, "total_steps": 25000, "vocabs": ph["vocabs"],
            "oracles": json.loads(op.read_text(encoding="utf-8")) if op.exists() else None, "runs": runs,
            "live_note": None if not list(RICH.glob("partial_bucket_*.json")) else f"LIVE: {n_all}/2500 runs ({len(runs)} finished runs shown), latest step {steps[-1] if steps else 0}"}


def F(r, key):
    """final metric, NaN-safe"""
    v = (r.get("final") or {}).get(key)
    return np.nan if v is None else float(v)


def peak_minus_final(r, key):
    xs = np.array([s[key] for s in r["snaps"]], float)
    return float(np.nanmax(xs) - xs[-1]) if np.isfinite(xs).any() else np.nan


def label(ax, s, x=-0.17, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")


def binned(x, y, edges, min_n=3):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    xs, ms, ses = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (x >= a) & (x < b)
        if s.sum() >= min_n:
            xs.append(np.exp(np.mean(np.log(x[s])))); ms.append(y[s].mean())
            ses.append(y[s].std(ddof=1) / np.sqrt(s.sum()))
    return np.array(xs), np.array(ms), np.array(ses)


def ratio_axis(ax, lo=0.04, hi=26):
    ax.set_xscale("log")
    ticks = [t for t in [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25] if lo <= t <= hi]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(lo, hi)
    ax.axvline(1.0, color=DIAG, ls="--", lw=1.6, alpha=0.9, zorder=1)
    ax.set_xlabel("capacity load  DFA / H")
    ax.grid(True, alpha=0.22)


# ------------------------------------------------------------------ shared pieces

def make_grid(d, fn):
    dfas, hs = d["dfa_targets"], d["h_values"]
    di = {v: i for i, v in enumerate(dfas)}; hi = {v: j for j, v in enumerate(hs)}
    acc = [[[] for _ in hs] for _ in dfas]
    for r in d["runs"]:
        if r["iters_to_solve"] is None:                             # unsolved runs are not shown
            continue
        v = fn(r)
        if v is not None and np.isfinite(v):
            acc[di[r["dfa_n"]]][hi[r["H"]]].append(v)
    return np.array([[np.median(c) if c else np.nan for c in row] for row in acc])


def heat(fig, ax, d, G, cmap, lo, hi_, title, lb, cbar_label=None, diag_col=DIAG):
    dfas, hs = d["dfa_targets"], d["h_values"]
    dh, dd = hs[1] - hs[0], dfas[1] - dfas[0]
    cm = plt.get_cmap(cmap).copy(); cm.set_bad("#DCDCDC")
    im = ax.imshow(G, origin="lower", extent=[hs[0] - dh / 2, hs[-1] + dh / 2, dfas[0] - dd / 2, dfas[-1] + dd / 2],
                   aspect="equal", cmap=cm, vmin=lo, vmax=hi_, interpolation="nearest")
    ax.plot([4, 100], [4, 100], color=diag_col, ls="--", lw=1.8)
    ax.set_xticks([20, 40, 60, 80, 100]); ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_xlabel("hidden size H"); ax.set_ylabel("minimal DFA states")
    ax.set_title(title, fontsize=10.6, fontweight="bold", pad=6)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=8.4)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=9)
    label(ax, lb, x=-0.30, y=1.02)
    return im


def arrays(d, min_dfa=8):
    runs = [r for r in d["runs"] if r["dfa_n"] >= min_dfa]
    A = {"runs": runs,
         "ratio": np.array([r["dfa_n"] / r["H"] for r in runs], float),
         "dfa": np.array([r["dfa_n"] for r in runs], float),
         "H": np.array([r["H"] for r in runs], float),
         # live runs (still training) are included so curves fill in during training
         "solved": np.array([r["iters_to_solve"] is not None for r in runs], dtype=bool),
         "truly_solved": np.array([r["iters_to_solve"] is not None for r in runs], dtype=bool)}
    return A


BANDS = [("DFA 8–28", 8, 28, "#9ECAE1"), ("DFA 32–60", 32, 60, "#4292C6"), ("DFA 64–100", 64, 100, "#08306B")]
EDGES = np.geomspace(0.07, 26, 22)


DFA_NORM = matplotlib.colors.Normalize(0, 100)
DFA_CMAP = plt.get_cmap("Blues")


def dfa_col(v):
    return DFA_CMAP(0.25 + 0.75 * DFA_NORM(v))


def band_curves(ax, A, y, only_solved=True, legend_loc=None, fig=None, cbar=True):
    """One line per DFA level vs hidden size H (median over reps); dot marks H = DFA on each line."""
    m0 = np.isfinite(y) & (A["solved"] if only_solved else True)
    for dv in sorted(set(A["dfa"].astype(int))):
        m = m0 & (A["dfa"] == dv)
        if m.sum() < 2:
            continue
        hs = np.array(sorted(set(A["H"][m])))
        mu = np.array([np.median(y[m & (A["H"] == h)]) for h in hs])
        col = dfa_col(dv)
        ax.plot(hs, mu, "-", color=col, lw=1.3, alpha=0.9)
        if dv in hs:
            ax.plot([dv], [mu[list(hs).index(dv)]], "o", color=DIAG, ms=3.2, mec="none", zorder=5)
    ax.set_xlim(0, 104); ax.set_xticks([4, 20, 40, 60, 80, 100]); ax.set_xlabel("hidden size H")
    ax.grid(True, alpha=0.22)
    if cbar and fig is not None:
        sm = plt.cm.ScalarMappable(norm=DFA_NORM, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", [dfa_col(v) for v in np.linspace(0, 100, 64)]))
        cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("minimal DFA states", fontsize=9); cb.ax.tick_params(labelsize=8)


H_NORM = matplotlib.colors.Normalize(0, 100)
H_CMAP = plt.get_cmap("Greens")


def h_col(v):
    return H_CMAP(0.25 + 0.75 * H_NORM(v))


def h_curves(ax, A, y, fig=None, cbar=True):
    """One line per hidden size H vs DFA size (median over reps, finished runs); dot marks DFA = H."""
    m0 = np.isfinite(y) & A["solved"]
    diag = []
    for hv in sorted(set(A["H"].astype(int))):
        m = m0 & (A["H"] == hv)
        if m.sum() < 2:
            continue
        ds = np.array(sorted(set(A["dfa"][m])))
        mu = np.array([np.median(y[m & (A["dfa"] == v)]) for v in ds])
        ax.plot(ds, mu, "-", color=h_col(hv), lw=1.3, alpha=0.9)
        if hv in ds:
            ax.plot([hv], [mu[list(ds).index(hv)]], "o", color=DIAG, ms=3.2, mec="none", zorder=5)
            diag.append((hv, mu[list(ds).index(hv)]))
    if diag:
        import matplotlib.patheffects as pe
        ax.plot(*zip(*sorted(diag)), "--o", color=DIAG, lw=2.6, ms=5, mec="white", mew=0.8, zorder=6,
                path_effects=[pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()])
    ax.set_xlim(0, 104); ax.set_xticks([8, 20, 40, 60, 80, 100]); ax.set_xlabel("minimal DFA states")
    ax.grid(True, alpha=0.22)
    if cbar and fig is not None:
        sm = plt.cm.ScalarMappable(norm=H_NORM, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "g", [h_col(v) for v in np.linspace(0, 100, 64)]))
        cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("hidden size H", fontsize=9); cb.ax.tick_params(labelsize=8)


# ------------------------------------------------------------------ Fig 4: capacity (learning time, dimension, cosine)

RATIO_NORM = LogNorm(0.08, 6)
RATIO_CMAP = plt.get_cmap("viridis")
R_EDGES = np.geomspace(0.08, 6.01, 36)


def ratio_lines(ax, A, get_y, x_of, only_solved=False):
    """Median curve per DFA/H bin, coloured on a continuous log colour scale."""
    for a, b in zip(R_EDGES[:-1], R_EDGES[1:]):
        m = (A["ratio"] >= a) & (A["ratio"] < b)
        m &= A["solved"]
        idx = np.where(m)[0]
        if len(idx) < 2:
            continue
        Ys = [np.asarray(get_y(A["runs"][i]), float) for i in idx]
        n = min(len(y) for y in Ys)
        if n == 0:
            continue
        Y = np.array([y[:n] for y in Ys])
        ax.plot(x_of(n), np.nanmedian(Y, 0), color=RATIO_CMAP(RATIO_NORM(np.sqrt(a * b))), lw=1.5, alpha=0.95)


def dfa_lines(ax, A, get_y, x_of):
    """Median curve per DFA size (over all H and reps, finished runs only)."""
    for dv in sorted(set(A["dfa"].astype(int))):
        idx = np.where(A["solved"] & (A["dfa"] == dv))[0]
        if len(idx) < 2:
            continue
        Ys = [np.asarray(get_y(A["runs"][i]), float) for i in idx]
        n = min(len(y) for y in Ys)
        if n == 0:
            continue
        ax.plot(x_of(n), np.nanmedian(np.array([y[:n] for y in Ys]), 0), color=dfa_col(dv), lw=1.5, alpha=0.95)


def dfa_cbar(fig, ax):
    sm = plt.cm.ScalarMappable(norm=DFA_NORM, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", [dfa_col(v) for v in np.linspace(0, 100, 64)]))
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("minimal DFA states", fontsize=9); cb.ax.tick_params(labelsize=8)


def ratio_cbar(fig, ax):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=RATIO_NORM, cmap=RATIO_CMAP), ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("capacity load DFA / H", fontsize=9); cb.ax.tick_params(labelsize=8)
    cb.set_ticks([0.1, 0.25, 0.5, 1, 2, 5]); cb.set_ticklabels(["0.1", "0.25", "0.5", "1", "2", "5"])


_BUCKET_CACHE = {}


def hidden_raster(d, vid, H, rep=0, n_t=120):
    """Hidden states of one finished run (final weights), teacher-forced on its probe stream."""
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    from probe_utils import N_PROBE, BURN
    for bi in range(4):
        bj = RICH / f"bucket_{bi}.json"
        if not bj.exists():
            continue
        if bi not in _BUCKET_CACHE:
            _BUCKET_CACHE[bi] = json.loads(bj.read_text(encoding="utf-8"))
        rr = _BUCKET_CACHE[bi]
        hit = [i for i, r in enumerate(rr) if r["vid"] == vid and r["H"] == H and r["rep"] == rep]
        if not hit:
            continue
        i = hit[0]; r = rr[i]
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        v = next(v for v in d["vocabs"] if v["vid"] == vid)
        V = len(v["chars"]); c2i = {c: k for k, c in enumerate(v["chars"])}
        Wxh = w["Wxh"][-1, i, :H, :V].astype(np.float64); Whh = w["Whh"][-1, i, :H, :H].astype(np.float64)
        bh = w["bh"][-1, i, :H].astype(np.float64)
        lab, *_ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + vid)
        seq = [c2i[c] for c in lab["char"]]
        h = np.zeros(H); hs = []
        for t, x in enumerate(seq[:BURN + n_t]):
            h = np.tanh(Wxh[:, x] + Whh @ h + bh)
            if t >= BURN:
                hs.append(h.copy())
        X = np.array(hs).T                               # H x T
        u, *_ = np.linalg.svd(X - X.mean(1, keepdims=True), full_matrices=False)
        X = X[np.argsort(u[:, 0])]
        return X, r
    return None, None


def fig4(d, raster_h=48, raster_dfa=(8, 24, 48, 96)):
    A = arrays(d)
    runs = A["runs"]
    it = np.array([np.log10(r["iters_to_solve"]) if r["iters_to_solve"] else np.nan for r in runs])
    pr = np.array([F(r, "d90") for r in runs]); uc = np.array([F(r, "si_dfa") for r in runs])
    cw = np.array([F(r, "cos_within") for r in runs]); cb = np.array([F(r, "cos_between") for r in runs])

    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(21, 17), facecolor="white", layout="constrained")
    sf = fig.subfigures(3, 1, height_ratios=[1, 0.9, 0.8], hspace=0.03)
    a1 = list(sf[0].subplots(1, 4))
    a2 = list(sf[1].subplots(1, 4)); a3 = list(sf[2].subplots(1, 4))

    ax = a1[0]
    h_curves(ax, A, it, fig=fig, cbar=False)
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ds_ = np.array(sorted(set(A["dfa"])))
    ax2.fill_between(ds_, 0, [np.mean(~A["truly_solved"][A["dfa"] == v]) for v in ds_], color="#BBBBBB", alpha=0.45,
                     step="mid", zorder=0)
    ax2.set_ylim(0, 1.6); ax2.set_yticks([0, 0.5, 1]); ax2.set_ylabel("fraction unsolved (grey)", color="#777")
    ax.set_ylabel("log₁₀ steps to ≤3% word error"); ax.set_title("Learning time", fontsize=10.6, fontweight="bold")
    label(ax, "A", x=-0.2)
    ax = a1[1]; h_curves(ax, A, pr, fig=fig, cbar=False); ax.set_ylabel("d90 (PCs for 90% variance)")
    ax.set_title("Dimensionality (d90)", fontsize=10.6, fontweight="bold"); label(ax, "B", x=-0.2)
    ins = ax.inset_axes([0.14, 0.62, 0.28, 0.28])
    dfas, hs = d["dfa_targets"], d["h_values"]; dh, dd = hs[1] - hs[0], dfas[1] - dfas[0]
    cm_ = plt.get_cmap("cividis").copy(); cm_.set_bad("#DCDCDC")
    Gd = make_grid(d, lambda r: F(r, "d90")); lo_, hi__ = np.nanmin(Gd), np.nanmax(Gd)
    im = ins.imshow(Gd, origin="lower", cmap=cm_, interpolation="nearest", vmin=lo_, vmax=hi__,
                    extent=[hs[0] - dh / 2, hs[-1] + dh / 2, dfas[0] - dd / 2, dfas[-1] + dd / 2])
    ins.set_aspect("equal", adjustable="box", anchor="NW")
    ins.plot([4, 100], [4, 100], color=DIAG, ls="--", lw=1.2)
    ins.set_xticks([4, 100]); ins.set_yticks([4, 100]); ins.tick_params(labelsize=10, pad=1)
    ins.set_xlabel("H", fontsize=11, labelpad=-4); ins.set_ylabel("DFA", fontsize=11, labelpad=-8)
    cax = ins.inset_axes([1.04, 0, 0.06, 1])
    cbi = fig.colorbar(im, cax=cax); cbi.set_ticks([lo_, hi__]); cbi.set_ticklabels([f"{lo_:.0f}", f"{hi__:.0f}"])
    cbi.ax.tick_params(labelsize=10, pad=1)
    ax = a1[2]; h_curves(ax, A, uc, fig=fig, cbar=False); ax.set_ylabel("mean single-unit SI (DFA state)")
    ax.set_title("Single-unit selectivity", fontsize=10.6, fontweight="bold"); label(ax, "C", x=-0.2)
    ax = a1[3]; h_curves(ax, A, cw - cb, fig=fig)
    ax.axhline(0, color="#666", lw=0.8); ax.set_ylim(-0.1, 1.3); ax.set_ylabel("Δcos (within − between DFA state)")
    ax.set_title("DFA-state alignment", fontsize=10.6, fontweight="bold"); label(ax, "D", x=-0.2)
    a1[0].text(0.02, 0.98, "red dashed: DFA = H", transform=a1[0].transAxes, ha="left", va="top", fontsize=10.5, fontweight="bold", color=DIAG)

    # ---- row 3: training dynamics and spectra, coloured by DFA/H
    ev = lambda n: np.maximum(np.arange(n) * d["eval_every"], 100)
    sn = lambda n: np.maximum(np.array(d["snap_steps"][:n]), 30)
    ax = a2[0]; dfa_lines(ax, A, lambda r: r["err_curve"], ev)
    ax.set_xscale("log"); ax.set_xlim(100, d["total_steps"]); ax.set_ylim(-0.02, 1.02)
    ax.axhline(0.03, color="#777", ls="--", lw=1); ax.set_xlabel("training iteration"); ax.set_ylabel("word error (free generation)")
    label(ax, "E", x=-0.25)
    ax = a2[1]; dfa_lines(ax, A, lambda r: r["ce_curve"], ev)
    ax.set_xscale("log"); ax.set_xlim(100, d["total_steps"]); ax.set_xlabel("training iteration")
    ax.set_ylabel("validation CE (nats / char)"); label(ax, "F", x=-0.25)
    ax = a2[2]; dfa_lines(ax, A, lambda r: [s["d90"] for s in r["snaps"]], sn)
    ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_xlabel("training iteration")
    ax.set_ylabel("d90 (PCs for 90% variance)"); label(ax, "G", x=-0.25)
    ax = a2[3]
    # PCs beyond H carry exactly zero variance, so pad to 20 with zeros
    pad20 = lambda r: (list((r.get("final") or {}).get("ev_pct") or [])[:20] + [0.0] * 20)[:20]         if (r.get("final") or {}).get("ev_pct") else []
    dfa_lines(ax, A, pad20, lambda n: np.arange(1, n + 1))
    ax.set_xlim(1, 20); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("PC index"); ax.set_ylabel("% variance explained")
    label(ax, "H", x=-0.25)
    dfa_cbar(fig, a2[3])

    # ---- row 4: hidden-state rasters at fixed H, increasing DFA
    for k, (ax, dv) in enumerate(zip(a3, raster_dfa)):
        vid = next(v["vid"] for v in d["vocabs"] if v["dfa_n"] == dv)
        X, r = hidden_raster(d, vid, raster_h)
        if r is not None:
            r = next((q for q in d["runs"] if q["vid"] == r["vid"] and q["H"] == r["H"] and q["rep"] == r["rep"]), r)
        if X is None:
            ax.text(0.5, 0.5, "not run yet", transform=ax.transAxes, ha="center", color="#999"); ax.axis("off")
            continue
        lim = np.percentile(np.abs(X), 98)
        ax.imshow(X, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(f"DFA = {dv},  H = {raster_h}  (DFA/H = {dv / raster_h:.2g})\n"
                      f"d90 = {F(r, 'd90'):.0f},  SI = {F(r, 'si_dfa'):.2f}", fontsize=9.6)
        if k == 0:
            ax.set_ylabel("hidden units (sorted by PC1)", fontsize=9)
            label(ax, "I", x=-0.12)
    a3[0].set_title("Hidden-state activity over 120 characters (final weights)", loc="left", fontsize=10.6,
                    fontweight="bold")

    if d.get("live_note"):
        fig.text(0.995, -0.004, d["live_note"], ha="right", va="top", fontsize=8, color="#C00")
    report_overlaps(fig)
    fig.savefig(OUT4, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT4)


# ------------------------------------------------------------------ Fig 5: tries and lookback

def fig5(d, dfa_row=48, h_tight=16, h_ample=100):
    A = arrays(d)
    runs, s_ = A["runs"], A["solved"]
    orc = d.get("oracles") or {}
    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(21, 16.5), facecolor="white", layout="constrained")
    sf = fig.subfigures(3, 1, hspace=0.03)
    r0 = sf[0].subplots(1, 4); r1 = sf[1].subplots(1, 4); r2 = sf[2].subplots(1, 3, width_ratios=[1, 1, 0.55], gridspec_kw={"wspace": 0.12})
    axs = np.empty((3, 4), dtype=object)
    axs[0, :] = r0; axs[1, :] = r1; axs[2, :3] = r2

    heat(fig, axs[0, 0], d, make_grid(d, lambda r: peak_minus_final(r, "k1")), "magma", 0, 0.25,
         "1-back forgetting (peak − final)", "A")
    heat(fig, axs[0, 1], d, make_grid(d, lambda r: F(r, "k1_in")), "YlGnBu", 0, 1,
         "Same-word 1-back decoding", "B")
    heat(fig, axs[0, 2], d, make_grid(d, lambda r: F(r, "k1_out")), "YlGnBu", 0, 1,
         "Previous-word 1-back decoding", "C")
    heat(fig, axs[0, 3], d, make_grid(d, lambda r: F(r, "trie")), "PuRd", 0, 1, "Trie-state decoding", "D",
         diag_col="#111")

    ax = axs[1, 0]
    for k in (1, 2, 3, 4):
        y = np.array([peak_minus_final(r, f"k{k}") for r in runs])
        x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=K_COLS[k], ms=4, lw=2, capsize=2, label=f"{k} back")
    ratio_axis(ax); ax.set_ylabel("post-peak decay (peak − final)")
    ax.legend(loc="upper left", fontsize=8.6, frameon=True, framealpha=0.95, edgecolor="#DDD"); label(ax, "E", x=-0.2)

    ax = axs[1, 1]
    for key, col, mk, lbl in [("k1_in", "#0072B2", "o", "same-word 1-back"), ("k1_out", "#D55E00", "^", "prev-word 1-back")]:
        y = np.array([F(r, key) for r in runs])
        x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
        ax.errorbar(x, m, se, fmt="-" + mk, color=col, ms=4, lw=2, capsize=2, label=lbl)
        if orc:
            o = np.array([orc[str(r["vid"])].get(key) for r in runs], float)
            x, m, _ = binned(A["ratio"][s_], o[s_], EDGES)
            ax.plot(x, m, ":", color=col, lw=1.6, label=lbl.split()[0] + " DFA-only oracle")
    ratio_axis(ax); ax.set_ylim(0, 1.05); ax.set_ylabel("decoding (chance-corr.)")
    ax.legend(loc="center left", fontsize=8.4, frameon=True, framealpha=0.95, edgecolor="#DDD"); label(ax, "F", x=-0.2)

    ax = axs[1, 2]
    y = np.array([F(r, "trie") for r in runs])
    x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
    ax.errorbar(x, m, se, fmt="-s", color="#CC79A7", ms=4, lw=2, capsize=2, label="trie state (network)")
    if orc:
        o = np.array([orc[str(r["vid"])]["trie"] for r in runs], float)
        x, m, _ = binned(A["ratio"][s_], o[s_], EDGES)
        ax.plot(x, m, ":", color="#CC79A7", lw=1.8, label="trie from DFA state only")
    for key, col, mk, ls, lbl in [("word_traj", "#111111", "o", "-", "word: full trajectory"),
                                  ("word_direct", "#0072B2", "^", "-", "word: single step")]:
        y = np.array([F(r, key) for r in runs])
        x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
        ax.errorbar(x, m, se, fmt=ls + mk, color=col, ms=4, lw=2, capsize=2, label=lbl)
    ratio_axis(ax); ax.set_ylim(0, 1.05); ax.set_ylabel("decoding (chance-corr.)")
    ax.legend(loc="center left", fontsize=8.4, frameon=True, framealpha=0.95, edgecolor="#DDD"); label(ax, "G", x=-0.2)

    ax = axs[1, 3]
    for k in (1, 2, 3, 4):
        y = np.array([F(r, f"k{k}") for r in runs])
        x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=K_COLS[k], ms=4, lw=2, capsize=2, label=f"{k} back")
        if orc:
            o = np.array([orc[str(r["vid"])][f"k{k}"] for r in runs], float)
            x, m, _ = binned(A["ratio"][s_], o[s_], EDGES)
            ax.plot(x, m, ":", color=K_COLS[k], lw=1.5)
    ratio_axis(ax); ax.set_ylim(0, 1.05); ax.set_ylabel("final k-back letter decoding (chance-corr.)")
    ax.legend(loc="lower left", fontsize=8.4, frameon=True, framealpha=0.95, edgecolor="#DDD", ncol=2,
              title="dotted = DFA-only oracle", title_fontsize=8)
    label(ax, "H", x=-0.2)

    sn = np.maximum(np.array(d["snap_steps"]), 30)

    def traj_panel(ax, H, lb):
        rr = [r for r in d["runs"] if r["dfa_n"] == dfa_row and r["H"] == H and r["iters_to_solve"] is not None]
        if not rr:
            ax.text(0.5, 0.5, f"H = {H}: not run yet", transform=ax.transAxes, ha="center", va="center", color="#999")
            label(ax, lb, x=-0.2)
            return
        series = [("dfa", "#D62728", "minimal DFA"), ("trie", "#E377C2", "trie state")] + \
                 [(f"k{k}", K_COLS[k], f"{k} back") for k in (1, 2, 3, 4)]
        for key, col, lbl in series:
            n_s = len(d["snap_steps"])
            Y = np.array([[s[key] for s in r["snaps"]] + [np.nan] * (n_s - len(r["snaps"])) for r in rr], float)
            m = np.nanmean(Y, 0); se = np.nanstd(Y, 0) / np.sqrt(len(rr))
            ax.plot(sn, m, "-", color=col, lw=2.1, label=lbl)
            ax.fill_between(sn, m - se, m + se, color=col, alpha=0.15, lw=0)
            if key.startswith("k") and orc:
                ax.axhline(np.nanmean([orc[str(r["vid"])][key] for r in rr]), color=col, ls="--", lw=1.2)
        acc = 1 - np.array([r["err_curve"] for r in rr], float)
        ev = np.maximum(np.arange(acc.shape[1]) * d["eval_every"], 30)
        ax.plot(ev, np.nanmean(acc, 0), color="k", ls="--", lw=1.6, label="word accuracy")
        ce = np.array([r["ce_curve"] for r in rr], float)
        axc = ax.twinx(); axc.spines["right"].set_visible(True)
        axc.plot(ev, np.nanmean(ce, 0), color="#E07B00", ls=":", lw=2.0)
        axc.set_ylim(3.1, 0.0); axc.set_ylabel("val CE / char (inverted)", color="#E07B00")
        axc.tick_params(axis="y", colors="#E07B00")
        ax.set_xscale("log"); ax.set_ylim(-0.03, 1.05); ax.set_xlim(30, d["total_steps"])
        ax.set_xlabel("training iteration"); ax.set_ylabel("decoding (chance-corr.) / accuracy")
        ax.set_title(f"{'Tight' if H < dfa_row else 'Ample'} capacity: H = {H}, DFA = {dfa_row} "
                     f"(DFA/H = {dfa_row / H:.2g})", fontweight="bold", fontsize=10.4)
        ax.grid(True, alpha=0.22); label(ax, lb, x=-0.2)

    traj_panel(axs[2, 0], h_tight, "I")
    traj_panel(axs[2, 1], h_ample, "J")
    h1, l1 = axs[2, 0].get_legend_handles_labels()
    h1.append(Line2D([0], [0], color="#E07B00", ls=":", lw=2)); l1.append("val CE (inverted, right axis)")
    h1.append(Line2D([0], [0], color="#777", ls="--", lw=1.2)); l1.append("DFA-only oracle (same colour)")
    axs[2, 2].axis("off")
    axs[2, 2].legend(h1, l1, loc="center left", fontsize=10, frameon=False, title="Panels I–J",
                     title_fontproperties={"weight": "bold"})

    if d.get("live_note"):
        fig.text(0.995, -0.004, d["live_note"], ha="right", va="top", fontsize=8, color="#C00")
    report_overlaps(fig)
    fig.savefig(OUT5, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", nargs="*", type=int, default=[4, 5])
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    data = load()
    print(f"{len(data['runs'])} runs loaded")
    if not data["runs"]:
        sys.exit(0)
    if 4 in a.fig: fig4(data)
    if 5 in a.fig: fig5(data)
