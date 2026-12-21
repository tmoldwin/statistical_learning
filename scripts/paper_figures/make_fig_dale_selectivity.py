"""Analyze what single units in Dale's-law ReLU RNNs are selective to:
minimal DFA state, current-word prefix (trie), 0-4 letters back,
comparing trained vs. untrained, E vs. I units, and ReLU sparsity.

Output: paper/figures/dale/fig_dale_selectivity.jpg
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "sweep"), str(REPO / "scripts" / "paper_figures" / "lib")]
from probe_utils import BURN, N_PROBE, build_stream_with_word_meta  # noqa: E402

RICH = REPO / "experiments" / "dale_paper" / "sgd_2d_100x100_rich"
OUT_FIG = REPO / "paper" / "figures" / "dale" / "fig_dale_selectivity.jpg"

TARGETS = [
    ("dfa",  "min.\nDFA",   "#111111"),
    ("trie", "prefix\n(trie)", "#7B3294"),
    ("k0",   "0 back\n(cur)", "#A6D96A"),
    ("k1",   "1 back",      "#66BD63"),
    ("k2",   "2 back",      "#238443"),
    ("k3",   "3 back",      "#2B8CBE"),
    ("k4",   "4 back",      "#084081"),
]


def unit_si_vec(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-unit selectivity index (r_max - r_rest) / (r_max + r_rest) on class-averaged rates."""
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
    dfa_n, H, Wxh0, Whh0, bh0, Wxh1, Whh1, bh1, words, chars, vid = job
    lab, *_ = build_stream_with_word_meta(words, N_PROBE, BURN, seed=100 + vid)
    c2i = {c: i for i, c in enumerate(chars)}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    ys = {
        "dfa":  np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)[1],
        "trie": np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)[1],
        "k0":   seq[T],
        "k1":   seq[T - 1],
        "k2":   seq[T - 2],
        "k3":   seq[T - 3],
        "k4":   seq[T - 4],
    }
    n_e = int(round(0.8 * H))
    res = {"dfa_n": dfa_n, "H": H}
    for tag, (Wxh, Whh, bh) in [("0", (Wxh0, Whh0, bh0)), ("1", (Wxh1, Whh1, bh1))]:
        h = np.zeros(H, dtype=np.float64)
        X = np.empty((L - BURN, H), dtype=np.float64)
        for t in range(L):
            h = np.maximum(0.0, Wxh[:, seq[t]] + Whh @ h + bh)
            if t >= BURN:
                X[t - BURN] = h
        if not np.isfinite(X).all():
            return None
        res[f"sp_{tag}"] = float(np.mean(X <= 1e-8))
        res[f"sp_e_{tag}"] = float(np.mean(X[:, :n_e] <= 1e-8))
        res[f"sp_i_{tag}"] = float(np.mean(X[:, n_e:] <= 1e-8)) if n_e < H else float("nan")
        for tk, _, _ in TARGETS:
            sv = unit_si_vec(X, ys[tk])
            res[f"{tk}_{tag}"] = float(np.nanmean(sv))
            res[f"{tk}_e_{tag}"] = float(np.nanmean(sv[:n_e]))
            res[f"{tk}_i_{tag}"] = float(np.nanmean(sv[n_e:])) if n_e < H else float("nan")
    return res


def main() -> None:
    ph = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}

    # Collect stratified sample of tightly-solved runs across DFA x H (up to ~120 runs for speed)
    cand = []
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        for i, r in enumerate(rr):
            ec = r.get("err_curve") or []
            if r["iters_to_solve"] is not None and ec and float(ec[-1]) <= 0.03:
                cand.append((bi, i, r["vid"], r["dfa_n"], r["H"]))
    cand.sort(key=lambda x: (x[3], x[4], x[2]))
    step = max(1, len(cand) // 120)
    picked = cand[::step][:120]

    jobs = []
    by_bi = {}
    for item in picked:
        by_bi.setdefault(item[0], []).append(item)
    for bi, items in by_bi.items():
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        for _, i, vid, dfa_n, H in items:
            v = vocabs[vid]
            V = len(v["chars"])
            jobs.append((
                dfa_n, H,
                w["Wxh"][0, i, :H, :V].astype(np.float64),
                w["Whh"][0, i, :H, :H].astype(np.float64),
                w["bh"][0, i, :H].astype(np.float64),
                w["Wxh"][-1, i, :H, :V].astype(np.float64),
                w["Whh"][-1, i, :H, :H].astype(np.float64),
                w["bh"][-1, i, :H].astype(np.float64),
                v["words"], v["chars"], vid,
            ))

    print(f"Computing target selectivity on {len(jobs)} tightly-solved Dale runs...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows = [r for r in ex.map(eval_one, jobs, chunksize=2) if r is not None]
    print(f"Valid runs: {len(rows)}", flush=True)

    # ---- Plot 2x2 ----
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.2,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(10.2, 7.2), facecolor="white", layout="constrained")
    xs = np.arange(len(TARGETS))
    bw = 0.36

    # A: Raw SI trained vs untrained
    ax = axs[0, 0]
    for idx, (tk, lbl, col) in enumerate(TARGETS):
        u = np.array([r[f"{tk}_0"] for r in rows], float)
        t = np.array([r[f"{tk}_1"] for r in rows], float)
        ax.bar(idx - bw / 2, np.nanmean(u), width=bw, color=col, alpha=0.35, edgecolor=col, lw=0.8)
        ax.bar(idx + bw / 2, np.nanmean(t), width=bw, color=col, alpha=0.92, edgecolor="#222", lw=0.7)
        ax.errorbar(idx - bw / 2, np.nanmean(u), np.nanstd(u) / np.sqrt(len(u)), color="#444", capsize=2, lw=1)
        ax.errorbar(idx + bw / 2, np.nanmean(t), np.nanstd(t) / np.sqrt(len(t)), color="#222", capsize=2, lw=1)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in TARGETS], fontsize=8.8)
    ax.set_ylim(0, 1.02); ax.set_ylabel("mean single-unit SI"); ax.grid(True, axis="y", alpha=0.22)
    ax.set_title("A. Selectivity by target (untrained vs. trained)", fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#555", alpha=0.35, edgecolor="#555", label="untrained"),
        Patch(facecolor="#555", alpha=0.92, edgecolor="#222", label="trained"),
    ], frameon=False, loc="upper right", ncol=2, fontsize=9.0)

    # B: Selectivity gain (trained - untrained), E vs I units
    ax = axs[0, 1]
    for idx, (tk, lbl, col) in enumerate(TARGETS):
        de = np.array([r[f"{tk}_e_1"] - r[f"{tk}_e_0"] for r in rows], float)
        di = np.array([r[f"{tk}_i_1"] - r[f"{tk}_i_0"] for r in rows], float)
        ax.bar(idx - bw / 2, np.nanmean(de), width=bw, color="#2B8CBE", alpha=0.90, edgecolor="#222", lw=0.7)
        ax.bar(idx + bw / 2, np.nanmean(di), width=bw, color="#E34A33", alpha=0.85, edgecolor="#222", lw=0.7)
        ax.errorbar(idx - bw / 2, np.nanmean(de), np.nanstd(de) / np.sqrt(np.isfinite(de).sum()), color="#222", capsize=2, lw=1)
        ax.errorbar(idx + bw / 2, np.nanmean(di), np.nanstd(di) / np.sqrt(np.isfinite(di).sum()), color="#222", capsize=2, lw=1)
    ax.axhline(0, color="#555", lw=0.9)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in TARGETS], fontsize=8.8)
    ax.set_ylabel("ΔSI  (trained − untrained)"); ax.grid(True, axis="y", alpha=0.22)
    ax.set_title("B. Selectivity gain: E (80%) vs. I (20%) units", fontweight="bold")
    ax.legend(handles=[
        Patch(facecolor="#2B8CBE", alpha=0.90, edgecolor="#222", label="E units (readout)"),
        Patch(facecolor="#E34A33", alpha=0.85, edgecolor="#222", label="I units (hidden)"),
    ], frameon=False, loc="upper right", fontsize=9.0)

    # C: DFA-state ΔSI vs minimal DFA size (E vs I)
    ax = axs[1, 0]
    dfas = np.array([r["dfa_n"] for r in rows], float)
    de_dfa = np.array([r["dfa_e_1"] - r["dfa_e_0"] for r in rows], float)
    di_dfa = np.array([r["dfa_i_1"] - r["dfa_i_0"] for r in rows], float)
    bins = np.linspace(4, 100, 10)
    bx, me, se_e, mi, se_i = [], [], [], [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (dfas >= a) & (dfas <= b)
        if m.sum() >= 3:
            bx.append(0.5 * (a + b))
            me.append(np.nanmean(de_dfa[m])); se_e.append(np.nanstd(de_dfa[m]) / np.sqrt(m.sum()))
            mi.append(np.nanmean(di_dfa[m])); se_i.append(np.nanstd(di_dfa[m]) / np.sqrt(np.isfinite(di_dfa[m]).sum()))
    ax.errorbar(bx, me, se_e, fmt="-o", color="#2B8CBE", lw=2.0, ms=5, capsize=2.5, label="E units")
    ax.errorbar(bx, mi, se_i, fmt="-s", color="#E34A33", lw=2.0, ms=5, capsize=2.5, label="I units")
    ax.axhline(0, color="#555", lw=0.9, ls="--")
    ax.set_xlabel("minimal DFA states"); ax.set_ylabel("DFA ΔSI  (trained − untrained)")
    ax.set_title("C. DFA selectivity gain vs. task complexity", fontweight="bold")
    ax.grid(True, alpha=0.22); ax.legend(frameon=False, loc="lower right")

    # D: ReLU sparsity (fraction of silent timesteps) vs minimal DFA size
    ax = axs[1, 1]
    sp0 = np.array([r["sp_0"] for r in rows], float)
    sp1 = np.array([r["sp_1"] for r in rows], float)
    s0m, s0e, s1m, s1e = [], [], [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (dfas >= a) & (dfas <= b)
        if m.sum() >= 3:
            s0m.append(np.nanmean(sp0[m])); s0e.append(np.nanstd(sp0[m]) / np.sqrt(m.sum()))
            s1m.append(np.nanmean(sp1[m])); s1e.append(np.nanstd(sp1[m]) / np.sqrt(m.sum()))
    ax.errorbar(bx, s0m, s0e, fmt="--o", color="#777777", lw=1.8, ms=4.5, capsize=2.5, label="untrained")
    ax.errorbar(bx, s1m, s1e, fmt="-o", color="#111111", lw=2.2, ms=5, capsize=2.5, label="trained")
    ax.set_xlabel("minimal DFA states"); ax.set_ylabel("fraction silent (rate = 0)")
    ax.set_ylim(0, 1.0); ax.set_title("D. ReLU population sparsity", fontweight="bold")
    ax.grid(True, alpha=0.22); ax.legend(frameon=False, loc="lower right")

    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")
    print("\nSummary (mean trained - untrained ΔSI):")
    for tk, lbl, _ in TARGETS:
        d_all = np.array([r[f"{tk}_1"] - r[f"{tk}_0"] for r in rows], float)
        d_e = np.array([r[f"{tk}_e_1"] - r[f"{tk}_e_0"] for r in rows], float)
        d_i = np.array([r[f"{tk}_i_1"] - r[f"{tk}_i_0"] for r in rows], float)
        print(f"  {tk:4s}: all={np.nanmean(d_all):+.3f}  E={np.nanmean(d_e):+.3f}  I={np.nanmean(d_i):+.3f}")
    print(f"  Sparsity (frac silent): untrained={np.nanmean(sp0):.3f} -> trained={np.nanmean(sp1):.3f}")


if __name__ == "__main__":
    main()
