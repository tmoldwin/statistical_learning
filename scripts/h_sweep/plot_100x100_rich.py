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
OUT4T = FIG_DIR / "fig_training_dfa_h.jpg"           # the same quantities over training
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
            r["_key"] = f"{bi}:{i}"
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


def ratio_axis(ax, lo=0.07, hi=6.5):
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
DFA_CMAP = plt.get_cmap("viridis")


def dfa_col(v):
    return DFA_CMAP(0.92 * DFA_NORM(v))           # stop before the palest yellow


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


def heat_inset(fig, ax, d, G, cmap, pos, lo=None, hi=None, diag_col=DIAG, fmt="{:.0f}"):
    """Small square DFA x H heatmap inset with a slim colorbar (end ticks only)."""
    ins = ax.inset_axes(pos)
    dfas, hs = d["dfa_targets"], d["h_values"]; dh, dd = hs[1] - hs[0], dfas[1] - dfas[0]
    cm_ = plt.get_cmap(cmap).copy(); cm_.set_bad("#DCDCDC")
    lo = np.nanmin(G) if lo is None else lo; hi = np.nanmax(G) if hi is None else hi
    im = ins.imshow(G, origin="lower", cmap=cm_, interpolation="nearest", vmin=lo, vmax=hi,
                    extent=[hs[0] - dh / 2, hs[-1] + dh / 2, dfas[0] - dd / 2, dfas[-1] + dd / 2])
    ins.set_aspect("equal", adjustable="box", anchor="NW")
    ins.plot([4, 100], [4, 100], color=diag_col, ls="--", lw=1.2)
    ins.set_xticks([4, 100]); ins.set_yticks([4, 100]); ins.tick_params(labelsize=10, pad=1)
    ins.set_xlabel("H", fontsize=11, labelpad=-4); ins.set_ylabel("DFA", fontsize=11, labelpad=-8)
    cax = ins.inset_axes([1.04, 0, 0.06, 1])
    cbi = fig.colorbar(im, cax=cax); cbi.set_ticks([lo, hi]); cbi.set_ticklabels([fmt.format(lo), fmt.format(hi)])
    cbi.ax.tick_params(labelsize=10, pad=1)
    return ins


def fig4(d, raster_h=48, raster_dfa=(8, 48, 96)):
    A = arrays(d)
    runs = A["runs"]
    it = np.array([np.log10(r["iters_to_solve"]) if r["iters_to_solve"] else np.nan for r in runs])
    pr = np.array([F(r, "d90") for r in runs])
    # SI changes with the number of categories even in untrained networks, so show what training adds
    srp = RICH / "unit_si_snaps_raw.json"
    sraw = json.loads(srp.read_text(encoding="utf-8")) if srp.exists() else {}
    uc = np.array([(lambda v: v[-1] - v[0] if v else np.nan)(sraw.get(r["_key"], [])) for r in runs])
    cw = np.array([F(r, "cos_within") for r in runs]); cb = np.array([F(r, "cos_between") for r in runs])

    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(17, 17), facecolor="white", layout="constrained")
    sf = fig.subfigures(3, 1, height_ratios=[1, 1, 0.85], hspace=0.03)
    r1 = list(sf[0].subplots(1, 3)); r2 = list(sf[1].subplots(1, 3))
    a1 = r1 + [r2[0]]                                       # final values vs DFA size (green = H)
    a3r = [r2[1], r2[2]]                                    # state-centroid directions + spectrum
    a3 = list(sf[2].subplots(1, 3))                         # row 3: hidden-state rasters
    # over-training panels go to their own figure (blue = DFA)
    fig_t = plt.figure(figsize=(17, 16.8), facecolor="white", layout="constrained")
    T_ = fig_t.subplots(3, 3)
    a2 = [T_[0, 0], T_[1, 0], T_[1, 1], T_[1, 2]]
    a4 = [a1[3], a2[3], a3r[0], a2[2]]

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
    heat_inset(fig, ax, d, make_grid(d, lambda r: F(r, "d90")), "cividis", [0.14, 0.62, 0.28, 0.28])
    ax = a1[2]; h_curves(ax, A, uc, fig=fig, cbar=True); ax.set_ylabel("single-unit SI, trained − untrained")
    ax.set_ylim(-0.1, 0.1); ax.axhline(0, color="#777", lw=1)
    ax.set_title("No selectivity gained in training", fontsize=10.6, fontweight="bold"); label(ax, "C", x=-0.2)
    a1[0].text(0.02, 0.98, "red dashed: DFA = H", transform=a1[0].transAxes, ha="left", va="top", fontsize=10.5, fontweight="bold", color=DIAG)

    # ---- row 3: training dynamics and spectra, coloured by DFA/H
    ev = lambda n: np.maximum(np.arange(n) * d["eval_every"], 30)
    sn = lambda n: np.maximum(np.array(d["snap_steps"][:n]), 30)
    ax = a2[0]; dfa_lines(ax, A, lambda r: r["err_curve"], ev)
    ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_ylim(-0.02, 1.02)
    ax.axhline(0.03, color="#777", ls="--", lw=1); ax.set_xlabel("training iteration"); ax.set_ylabel("word error (free generation)")
    ax.set_title("Word error", fontsize=10.6, fontweight="bold"); label(ax, "A", x=-0.25)
    ax = a2[1]; dfa_lines(ax, A, lambda r: [s["d90"] for s in r["snaps"]], sn)
    ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_xlabel("training iteration")
    ax.set_ylabel("d90 (PCs for 90% variance)"); ax.set_title("Dimensionality (d90)", fontsize=10.6, fontweight="bold"); label(ax, "D", x=-0.25)
    ax = a3r[1]
    # PCs beyond H carry exactly zero variance, so pad to 20 with zeros
    pad20 = lambda r: (list((r.get("final") or {}).get("ev_pct") or [])[:20] + [0.0] * 20)[:20]         if (r.get("final") or {}).get("ev_pct") else []
    dfa_lines(ax, A, pad20, lambda n: np.arange(1, n + 1))
    ax.set_xlim(1, 20); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("PC index"); ax.set_ylabel("% variance explained")
    label(ax, "F", x=-0.25)
    dfa_cbar(fig, a3r[1])

    # ---- row 3: DFA-state geometry (per-unit RMS distance within/between DFA states, directions used by centroids)
    cgp = RICH / "centroid_geom.json"
    cg = json.loads(cgp.read_text(encoding="utf-8")) if cgp.exists() else {}
    rdp = RICH / "rms_dist.json"
    rd = json.loads(rdp.read_text(encoding="utf-8")) if rdp.exists() else {}
    get_dw = lambda r: rd.get(r["_key"], {}).get("within", [])
    get_db = lambda r: rd.get(r["_key"], {}).get("between", [])
    get_p = lambda r: cg.get(r["_key"], {}).get("pr_norm", [])
    dw = np.array([(get_dw(r) or [np.nan])[-1] for r in runs], float)
    db = np.array([(get_db(r) or [np.nan])[-1] for r in runs], float)
    pn = np.array([(get_p(r) or [np.nan])[-1] for r in runs], float)
    ylw = r"per-unit RMS distance  $\|\mathbf{h}_i - \mathbf{h}_j\|_2 / \sqrt{H}$"
    ylp = "directions used by state centroids" + chr(10) + "(PR / min(K−1, H))"

    # Fig 3D: two side-by-side DFA x H heatmaps (d_within vs d_between) on a shared [0, 1.3] scale
    ax = a4[0]; ax.axis("off")
    ax.set_title("Prefix distance: same vs. different DFA state", fontsize=10.6, fontweight="bold", pad=14)
    label(ax, "D", x=-0.2)
    g_dw = make_grid(d, lambda r: (rd.get(r["_key"], {}).get("within") or [np.nan])[-1])
    g_db = make_grid(d, lambda r: (rd.get(r["_key"], {}).get("between") or [np.nan])[-1])
    hs_g, ds_g = d["h_values"], d["dfa_targets"]
    cmap_d = plt.cm.viridis.copy(); cmap_d.set_bad("#CCCCCC")
    im_last = None
    for idx_h, (grid_, sub_t, xpos) in enumerate([
        (g_dw, "same DFA\n(distinct prefixes)", 0.00),
        (g_db, "different DFA\nstates", 0.47),
    ]):
        sub = ax.inset_axes([xpos, 0.06, 0.42, 0.80])
        im_last = sub.imshow(grid_, origin="lower", aspect="auto", cmap=cmap_d, vmin=0.0, vmax=1.3,
                             extent=[hs_g[0], hs_g[-1], ds_g[0], ds_g[-1]], interpolation="nearest")
        sub.plot([hs_g[0], hs_g[-1]], [hs_g[0], hs_g[-1]], "--", color=DIAG, lw=1.2)
        sub.set_title(sub_t, fontsize=9.2, fontweight="bold", pad=4)
        sub.set_xlabel("hidden size H", fontsize=9.2)
        sub.set_xticks([4, 50, 100]); sub.set_yticks([4, 50, 100])
        if idx_h == 0:
            sub.set_ylabel("minimal DFA states", fontsize=9.5)
        else:
            sub.set_yticklabels([])
        sub.spines["top"].set_visible(True); sub.spines["right"].set_visible(True)
    cax_d = ax.inset_axes([0.92, 0.06, 0.035, 0.80])
    cb_d = fig.colorbar(im_last, cax=cax_d)
    cb_d.set_ticks([0.0, 0.65, 1.3]); cb_d.ax.tick_params(labelsize=8.8)
    cb_d.set_label(r"per-unit RMS dist  $\|\mathbf{h}_i - \mathbf{h}_j\|_2 / \sqrt{H}$", fontsize=8.8)

    # Fig 4F: same DFA over training (viridis solid) vs different DFA (Oranges/Reds dashed)
    ds_all = sorted(set(A["dfa"].astype(int)))
    ax = a4[1]; dfa_lines(ax, A, get_dw, sn)
    R_CMAP = plt.cm.OrRd
    for dv in ds_all:
        rr = [r for r in A["runs"] if r["iters_to_solve"] is not None and r["dfa_n"] == dv]
        if not rr:
            continue
        ys = np.array([get_db(r) for r in rr], float)
        col_r = R_CMAP(0.32 + 0.60 * (dv - min(ds_all)) / max(1, max(ds_all) - min(ds_all)))
        ax.plot(sn(ys.shape[1]), np.nanmedian(ys, 0), "--", color=col_r, lw=1.2, alpha=0.8)
    ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_ylim(0, 1.35)
    ax.set_xlabel("training iteration"); ax.set_ylabel(ylw); ax.grid(True, alpha=0.22)
    ax.legend(handles=[Line2D([0], [0], color=dfa_col(50), lw=2.0, label="same DFA (distinct prefixes)"),
                       Line2D([0], [0], color=R_CMAP(0.70), lw=1.8, ls="--", label="different DFA states")],
              loc="upper left", fontsize=8.4, frameon=False)
    ax.set_title("Prefix distance: same vs. different DFA state", fontsize=10.6, fontweight="bold"); label(ax, "F", x=-0.25)
    dfa_cbar(fig_t, a4[1])
    ax = a4[2]; h_curves(ax, A, pn, fig=fig, cbar=False); ax.set_ylim(0, 1.0); ax.set_ylabel(ylp)
    ax.set_title("Directions used by DFA states", fontsize=10.6, fontweight="bold"); label(ax, "E", x=-0.2)
    ax = a4[3]; dfa_lines(ax, A, get_p, sn); ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_ylim(0, 1.0)
    ax.set_xlabel("training iteration"); ax.set_ylabel(ylp); ax.grid(True, alpha=0.22); ax.set_title("DFA states collapse, then spread out", fontsize=10.6, fontweight="bold"); label(ax, "E", x=-0.25)

    # training figure, top row: DFA-state decoding and single-unit selectivity over training
    ax = T_[0, 1]; dfa_lines(ax, A, lambda r: [s_["dfa"] for s_ in r["snaps"]], sn)
    ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_ylim(-0.02, 1.02); ax.grid(True, alpha=0.22)
    ax.set_xlabel("training iteration"); ax.set_ylabel("DFA-state decoding (chance-corr.)")
    ax.set_title("DFA-state decoding", fontsize=10.6, fontweight="bold"); label(ax, "B", x=-0.25)
    ax = T_[0, 2]; dfa_lines(ax, A, lambda r: [s_["trie"] for s_ in r["snaps"]], sn)
    ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_ylim(-0.02, 1.02); ax.grid(True, alpha=0.22)
    ax.set_xlabel("training iteration"); ax.set_ylabel("trie-state decoding (chance-corr.)")
    ax.set_title("Trie-state decoding", fontsize=10.6, fontweight="bold"); label(ax, "C", x=-0.25)
    dfa_cbar(fig_t, T_[0, 2])

    # training figure, bottom row: the weights (W_hh rank tracks d90; weight size set by DFA size)
    wsp = RICH / "weight_spectra.json"
    wj = json.loads(wsp.read_text(encoding="utf-8")) if wsp.exists() else {}
    wcur = lambda k: (lambda r: [np.nan if v is None else v for v in wj.get(r['_key'], {}).get(k, [])])
    for c, (k, ylab, title, lb) in enumerate((("sv_pr", r"effective rank of $W_{hh}$", "Recurrent weights collapse to low rank, then expand", "G"),
                                             ("n_xh", r"$\|W_{xh}\|_F$", "Input weights grow with DFA size", "H"),
                                             ("n_hh", r"$\|W_{hh}\|_F$", "Recurrent weights grow with DFA size", "I"))):
        ax = T_[2, c]; dfa_lines(ax, A, wcur(k), sn)
        ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.grid(True, alpha=0.22)
        ax.set_xlabel("training iteration"); ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10.6, fontweight="bold"); label(ax, lb, x=-0.25)
    dfa_cbar(fig_t, T_[2, 2])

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
                      f"d90 = {F(r, 'd90'):.0f}", fontsize=9.6)
        if k == 0:
            ax.set_ylabel("hidden units (sorted by PC1)", fontsize=9)
            label(ax, "G", x=-0.12)
    a3[0].set_title("Hidden-state activity over 120 characters (final weights)", loc="left", fontsize=10.6,
                    fontweight="bold")

    if d.get("live_note"):
        fig.text(0.995, -0.004, d["live_note"], ha="right", va="top", fontsize=8, color="#C00")
    report_overlaps(fig)
    fig.savefig(OUT4, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT4)
    report_overlaps(fig_t)
    fig_t.savefig(OUT4T, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig_t); print("Saved", OUT4T)


# ------------------------------------------------------------------ Fig 5: tries and lookback

def fig5(d, dfa_row=48, h_tight=16, h_ample=100):
    A = arrays(d)
    runs, s_ = A["runs"], A["solved"]
    orc = d.get("oracles") or {}
    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(17, 16.5), facecolor="white", layout="constrained")
    G_ = fig.subplots(3, 3)
    # row 1: trajectories + forgetting; row 2: k-back all / same word / previous word; row 3: cross-boundary decay, 3-way carryover geometry, trie
    r1 = [G_[0, 0], G_[0, 1], G_[2, 2]]; r0 = [G_[0, 2], G_[1, 0], G_[1, 1], G_[1, 2]]
    bold = dict(fontsize=10.6, fontweight="bold", pad=22)

    ax = r0[0]
    for k in (1, 2, 3, 4):
        y = np.array([peak_minus_final(r, f"k{k}") for r in runs])
        x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=K_COLS[k], ms=4, lw=2, capsize=2, label=f"{k} back")
    ratio_axis(ax); ax.set_ylabel("post-peak decay (peak − final)"); ax.set_title("Forgetting of earlier letters", **bold)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.995), fontsize=8.8, ncol=4, frameon=False,
              handlelength=1.6, columnspacing=1.0, borderaxespad=0.2); label(ax, "C", x=-0.2)
    heat_inset(fig, ax, d, make_grid(d, lambda r: peak_minus_final(r, "k1")), "magma", [0.11, 0.57, 0.30, 0.30],
               lo=0, hi=0.25, fmt="{:.2g}")

    ax = r0[1]
    for k in (1, 2, 3, 4):
        y = np.array([F(r, f"k{k}") for r in runs])
        x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=K_COLS[k], ms=4, lw=2, capsize=2)
        if orc:
            o = np.array([orc[str(r["vid"])][f"k{k}"] for r in runs], float)
            x, m, _ = binned(A["ratio"][s_], o[s_], EDGES)
            ax.plot(x, m, ":", color=K_COLS[k], lw=1.5)
    ratio_axis(ax); ax.set_ylim(0, 1.05); ax.set_ylabel("final letter decoding (chance-corr.)")
    ax.set_title("k-back letter decoding (all letters)", **bold)
    ax.legend(handles=[Line2D([0], [0], color="#444", lw=2, marker="o", ms=4, label="network"),
                       Line2D([0], [0], color="#444", lw=1.5, ls=":", label="DFA-only oracle")],
              loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=8.8, frameon=False, borderaxespad=0.2)
    label(ax, "D", x=-0.2)

    for ax, sfx, ttl, lb, pos in [(r0[2], "in", "Same-word k-back letter decoding", "E", [0.12, 0.74, 0.24, 0.24]),
                                  (r0[3], "out", "Previous-word k-back letter decoding", "F", [0.12, 0.74, 0.24, 0.24])]:
        for k in (1, 2, 3, 4):
            key = f"k{k}_{sfx}"
            y = np.array([F(r, key) for r in runs])
            x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
            ax.errorbar(x, m, se, fmt="-o", color=K_COLS[k], ms=4, lw=2, capsize=2, label=f"{k} back")
            if orc:
                o = np.array([orc[str(r["vid"])].get(key) for r in runs], float)
                x, m, _ = binned(A["ratio"][s_], o[s_], EDGES)
                ax.plot(x, m, ":", color=K_COLS[k], lw=1.5)
        ratio_axis(ax); ax.set_ylim(0, 1.05)
        ax.set_ylabel("final letter decoding (chance-corr.)"); ax.set_title(ttl, **bold)
        ax.legend(handles=[Line2D([0], [0], color="#444", lw=2, marker="o", ms=4, label="network"),
                           Line2D([0], [0], color="#444", lw=1.5, ls=":", label="DFA-only oracle")],
                  loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=8.8, frameon=False,
                  borderaxespad=0.2)
        label(ax, lb, x=-0.2)

    # G: Active forgetting is cross-boundary
    ax = G_[2, 0]
    for key, col, lbl in [
        ("k1_out", "#D62728", "previous word"),
        ("k1",     "#444444", "all letters"),
        ("k1_in",  "#1F77B4", "current word"),
    ]:
        y = np.array([peak_minus_final(r, key) for r in runs], float)
        x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=col, ms=4, lw=2, capsize=2, label=lbl)
    ratio_axis(ax); ax.set_ylim(-0.02, 0.72); ax.set_ylabel("post-peak decay (1-back, peak − final)")
    ax.set_title("Active forgetting is cross-boundary", **bold)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=8.8, frameon=False,
              borderaxespad=0.2, handlelength=1.5, columnspacing=0.9)
    label(ax, "G", x=-0.2)

    # H: Probe-free state geometry (3-way split)
    ax = G_[2, 1]
    cdp = RICH / "carryover_distance.json"
    cd = json.loads(cdp.read_text(encoding="utf-8")) if cdp.exists() else {}
    for key, col, lbl in [
        ("frac_dfa",        "#222222", "DFA states"),
        ("frac_trie_extra", "#1F77B4", "current-word prefix"),
        ("frac_prev",       "#D62728", "previous-word carryover"),
    ]:
        raw = np.array([np.sqrt(max((cd.get(r.get("_key", ""), {}) or {}).get(key, np.nan), 0.0)) for r in runs], float)
        base = {}
        for dv in sorted(set(A["dfa"].astype(int))):
            mb = s_ & np.isfinite(raw) & (A["dfa"] == dv) & (A["H"] == 100)
            if mb.any():
                base[dv] = float(np.median(raw[mb]))
        rel = np.array([
            raw[i] / base[int(A["dfa"][i])]
            if int(A["dfa"][i]) in base and base[int(A["dfa"][i])] > 1e-6 else np.nan
            for i in range(len(runs))
        ], float)
        m_use = s_ & (A["dfa"] >= 16)
        x, m, se = binned(A["ratio"][m_use], rel[m_use], EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=col, ms=4, lw=2, capsize=2, label=lbl)
    ratio_axis(ax); ax.axhline(1.0, color="#666", ls=":", lw=1.2)
    ax.set_ylim(0, 1.32); ax.set_ylabel("RMS spread / ample baseline (H = 100)")
    ax.set_title("Probe-free state geometry (3-way split)", **bold)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=8.3, frameon=False,
              borderaxespad=0.2, handlelength=1.3, columnspacing=0.6)
    label(ax, "H", x=-0.2)

    # I: Trie-state decoding (with mean +/- s.e.m. and minimal-DFA reference)
    ax = r1[2]
    y = np.array([F(r, "trie") for r in runs])
    y_dfa = np.array([F(r, "dfa") for r in runs])
    for dv in sorted(set(A["dfa"].astype(int))):
        m_ = s_ & np.isfinite(y) & (A["dfa"] == dv)
        if m_.sum() < 2:
            continue
        hs_ = np.array(sorted(set(A["H"][m_])))
        mu = np.array([np.median(y[m_ & (A["H"] == h)]) for h in hs_])
        ax.plot(dv / hs_, mu, "-", color=dfa_col(dv), lw=1.1, alpha=0.55)
    x_t, m_t, se_t = binned(A["ratio"][s_], y[s_], EDGES)
    ax.errorbar(x_t, m_t, se_t, fmt="-o", color="#111111", ms=4.2, lw=2.2, capsize=2, zorder=5)
    x_d, m_d, _ = binned(A["ratio"][s_], y_dfa[s_], EDGES)
    ax.plot(x_d, m_d, "-.", color="#D62728", lw=1.8, zorder=4)
    handles_i = [
        Line2D([0], [0], color="#D62728", lw=1.8, ls="-.", label="DFA"),
        Line2D([0], [0], color="#111111", lw=2.2, marker="o", ms=4, label="trie mean"),
        Line2D([0], [0], color=dfa_col(60), lw=1.4, label="per DFA"),
    ]
    if orc:
        o = np.array([orc[str(r["vid"])]["trie"] for r in runs], float)
        x_o, m_o, _ = binned(A["ratio"][s_], o[s_], EDGES)
        ax.plot(x_o, m_o, ":", color="#444", lw=2)
        handles_i.append(Line2D([0], [0], color="#444", lw=2, ls=":", label="oracle"))
    ax.legend(handles=handles_i, loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=4,
              fontsize=8.3, frameon=False, borderaxespad=0.2, handlelength=1.2, columnspacing=0.6)
    ratio_axis(ax); ax.set_ylim(0.72, 1.02); ax.set_ylabel("state decoding (chance-corr.)")
    ax.set_title("Trie-state decoding", **bold); label(ax, "I", x=-0.2)
    cax = ax.inset_axes([0.08, 0.11, 0.40, 0.04])
    cb_ = fig.colorbar(plt.cm.ScalarMappable(norm=DFA_NORM, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", [dfa_col(v) for v in np.linspace(0, 100, 64)])), cax=cax, orientation="horizontal")
    cb_.set_ticks([0, 50, 100]); cb_.ax.tick_params(labelsize=8.5)
    cb_.set_label("minimal DFA states (line colour)", fontsize=8.5)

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
            ax.plot(sn, m, "-." if key in ("dfa", "trie") else "-", color=col, lw=2.1, label=lbl)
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
                     f"(DFA/H = {dfa_row / H:.2g})", fontweight="bold", fontsize=10.4, pad=52)
        ax.grid(True, alpha=0.22); label(ax, lb, x=-0.2)

    traj_panel(r1[0], h_tight, "A")
    traj_panel(r1[1], h_ample, "B")
    h1, l1 = r1[0].get_legend_handles_labels()
    leg = dict(loc="lower center", bbox_to_anchor=(0.5, 0.995), frameon=False, fontsize=9.4,
               handlelength=1.8, columnspacing=1.1, borderaxespad=0.2)
    h1 = h1 + [Line2D([0], [0], color="#E07B00", ls=":", lw=2), Line2D([0], [0], color="#777", ls="--", lw=1.2)]
    l1 = l1 + ["val CE (right axis, inv.)", "DFA-only oracle (same colour)"]
    # row-major display order: [DFA, trie, word acc] / [1, 2, val CE] / [3, 4, oracle]
    rows = [[0, 1, 6], [2, 3, 7], [4, 5, 8]]
    order = [rows[r][c] for c in range(3) for r in range(3)]
    r1[0].legend([h1[i] for i in order], [l1[i] for i in order], ncol=3, **leg)
    r1[1].text(0.5, 1.02, "legend as in A", transform=r1[1].transAxes, ha="center", va="bottom", fontsize=9.4, color="#555")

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
