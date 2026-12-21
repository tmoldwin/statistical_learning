"""Measure true learned DFA selectivity BEYOND current character (k0):
  1. Within-character DFA SI (SI_{DFA|k0}): SI computed among DFA states that share the same current letter.
  2. Extra variance explained by DFA beyond k0: dR2 = (SS_DFA - SS_k0) / SS_total.

Evaluates the 10 exact 50-DFA vocabularies (H = 80, E = 20%..90% + unconstrained ReLU controls).

Outputs:
  experiments/dale_ei_50dfa/dfa_beyond_k0.json
  paper/figures/dale/fig_dale_dfa_beyond_k0.jpg
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts" / "sweep"),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]

from cpu_rnn import forward, generate, train  # noqa: E402
from probe_utils import BURN, N_PROBE, build_stream_with_word_meta  # noqa: E402
from rnn.rnn_dyn import init_dale_weights, make_dale_signs  # noqa: E402
from run_dale_ei_50dfa import (  # noqa: E402
    EVAL_EVERY,
    GEN_LEN,
    H_SIZE,
    LR,
    TARGET_ACC,
    TOTAL_STEPS,
    T_BPTT,
    char_stream,
    unit_si_vec,
    word_accuracy,
)

SRC_JSON = REPO / "experiments" / "dale_ei_50dfa" / "results.json"
OUT_JSON = REPO / "experiments" / "dale_ei_50dfa" / "dfa_beyond_k0.json"
OUT_FIG = REPO / "paper" / "figures" / "dale" / "fig_dale_dfa_beyond_k0.jpg"
E_FRACS = [round(0.1 * k, 1) for k in range(2, 10)]  # 20% .. 90% E


def within_char_dfa_si(X: np.ndarray, y_dfa: np.ndarray, y_k0: np.ndarray) -> np.ndarray:
    """Mean per-unit SI among DFA states sharing the same current character k0."""
    H = X.shape[1]
    chars = np.unique(y_k0)
    per_c = []
    for c in chars:
        m_c = (y_k0 == c)
        states_c = np.unique(y_dfa[m_c])
        if len(states_c) < 2:
            continue
        means = np.vstack([X[m_c & (y_dfa == s)].mean(axis=0) for s in states_c])
        rmax = means.max(axis=0)
        rrest = (means.sum(axis=0) - rmax) / (len(states_c) - 1)
        denom = rmax + rrest
        si_c = np.full(H, np.nan)
        ok = denom > 1e-8
        si_c[ok] = (rmax[ok] - rrest[ok]) / denom[ok]
        per_c.append(si_c)
    if not per_c:
        return np.full(H, np.nan)
    M = np.vstack(per_c)
    out = np.full(H, np.nan)
    for u in range(H):
        v = M[:, u]
        v = v[np.isfinite(v)]
        if len(v) > 0:
            out[u] = float(np.mean(v))
    return out


def r2_decomposition(X: np.ndarray, y_dfa: np.ndarray, y_k0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-unit (R2_k0, R2_dfa, dR2 = R2_dfa - R2_k0) where R2 = SS_between / SS_total."""
    H = X.shape[1]
    mu = X.mean(axis=0, keepdims=True)
    ss_tot = np.sum((X - mu) ** 2, axis=0)
    ss_k0 = np.zeros(H, dtype=np.float64)
    for c in np.unique(y_k0):
        m = (y_k0 == c)
        ss_k0 += m.sum() * (X[m].mean(axis=0) - mu[0]) ** 2
    ss_dfa = np.zeros(H, dtype=np.float64)
    for s in np.unique(y_dfa):
        m = (y_dfa == s)
        ss_dfa += m.sum() * (X[m].mean(axis=0) - mu[0]) ** 2
    r2_k0 = np.full(H, np.nan)
    r2_dfa = np.full(H, np.nan)
    ok = ss_tot > 1e-12
    r2_k0[ok] = ss_k0[ok] / ss_tot[ok]
    r2_dfa[ok] = ss_dfa[ok] / ss_tot[ok]
    dr2 = np.clip(r2_dfa - r2_k0, 0.0, 1.0)
    return r2_k0, r2_dfa, dr2


def eval_one(job: tuple[dict, float | None, int]) -> dict:
    v, e_frac, H = job
    vid, words, chars = v["vid"], v["words"], v["chars"]
    V = len(chars)
    c2i = {c: i for i, c in enumerate(chars)}
    dale = e_frac is not None

    lab, *_ = build_stream_with_word_meta(words, N_PROBE, BURN, seed=100 + vid)
    probe_seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(probe_seq) - 1
    y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)[1]
    y_k0 = probe_seq[BURN:L]

    seed = 500_000 + vid * 1000 + H
    rng = np.random.default_rng(seed)
    if dale:
        signs = make_dale_signs(H, e_frac)
        Wxh, Whh, Why = init_dale_weights(H, V, signs, rng=rng)
        n_exc = int((signs > 0).sum())
        exc, inh = signs > 0, signs < 0
    else:
        Wxh = rng.standard_normal((H, V)) * 0.01
        Whh = rng.standard_normal((H, H)) * 0.01
        Why = rng.standard_normal((V, H)) * 0.01
        n_exc = 0
        exc, inh = np.ones(H, dtype=bool), np.zeros(H, dtype=bool)

    Wxh = np.ascontiguousarray(Wxh, np.float32)
    Whh = np.ascontiguousarray(Whh, np.float32)
    Why = np.ascontiguousarray(Why, np.float32)
    bh, by, h = np.zeros(H, np.float32), np.zeros(V, np.float32), np.zeros(H, np.float32)

    stream = char_stream(words, c2i, 30_000 + vid * 1000 + H, TOTAL_STEPS * T_BPTT + 1)
    rng_gen = np.random.default_rng(seed + 1)
    x0 = chars.index(words[0][0])

    X0, _ = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, True)
    X0 = X0.astype(np.float64)

    err_curve = []
    iters_to_solve = None
    for step in range(EVAL_EVERY, TOTAL_STEPS + 1, EVAL_EVERY):
        train(Wxh, Whh, Why, bh, by, h, stream, LR, step - EVAL_EVERY, EVAL_EVERY, T_BPTT, n_exc, True, dale)
        ids = generate(Wxh, Whh, Why, bh, by, x0, rng_gen.random(GEN_LEN), True)
        acc = word_accuracy("".join(chars[i] for i in ids), words)
        err_curve.append(1.0 - acc)
        if iters_to_solve is None and acc >= TARGET_ACC:
            iters_to_solve = int(step)

    X1, _ = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, True)
    X1 = X1.astype(np.float64)

    row: dict = {
        "vid": vid,
        "e_frac": e_frac,
        "solved": iters_to_solve is not None,
        "tight_solved": (iters_to_solve is not None) and (err_curve[-1] <= 0.03),
    }

    for tag, X in [("0", X0), ("1", X1)]:
        si_raw = unit_si_vec(X, y_dfa)
        si_wc = within_char_dfa_si(X, y_dfa, y_k0)
        r2_k0, r2_dfa, dr2 = r2_decomposition(X, y_dfa, y_k0)
        for name, vec in [("si_raw", si_raw), ("si_wc", si_wc), ("r2_k0", r2_k0), ("r2_dfa", r2_dfa), ("dr2", dr2)]:
            row[f"{name}_all_{tag}"] = float(np.nanmean(vec))
            row[f"{name}_e_{tag}"] = float(np.nanmean(vec[exc])) if exc.any() else float("nan")
            row[f"{name}_i_{tag}"] = float(np.nanmean(vec[inh])) if inh.any() else float("nan")
    return row


def plot_paired_2x3(rows: list[dict], relu_rows: list[dict]) -> None:
    dale = [r for r in rows if r["tight_solved"]]
    relu = [r for r in relu_rows if r["tight_solved"]]
    e_fracs = sorted({r["e_frac"] for r in dale})
    cmap = plt.get_cmap("plasma")
    norm = Normalize(vmin=10, vmax=100)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.0,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 3, figsize=(11.4, 7.6), facecolor="white", layout="constrained")
    rng = np.random.default_rng(0)

    specs = [
        (0, "si_wc", "within-char DFA SI  (SI_{DFA | k0})", (-0.03, 0.92), ["A. Dale E units", "B. Dale I units", "C. Unconstrained ReLU"]),
        (1, "dr2",   "extra DFA variance  (R²_DFA − R²_k0)", (-0.03, 0.92), ["D. Dale E units", "E. Dale I units", "F. Unconstrained ReLU"]),
    ]

    for row_i, metric, ylabel, ylim, titles in specs:
        for col_i, kind in enumerate(("e", "i")):
            ax = axs[row_i, col_i]
            all_0, all_1 = [], []
            for ef in e_fracs:
                col = cmap(norm(int(round(ef * 100))))
                sub = [r for r in dale if abs(r["e_frac"] - ef) < 1e-6]
                pairs = [(r[f"{metric}_{kind}_0"], r[f"{metric}_{kind}_1"]) for r in sub]
                pairs = [(a, b) for a, b in pairs if np.isfinite(a) and np.isfinite(b)]
                if not pairs:
                    continue
                for a, b in pairs:
                    jit = rng.uniform(-0.04, 0.04)
                    ax.plot([0 + jit, 1 + jit], [a, b], color=col, alpha=0.25, lw=1.0, zorder=1)
                    all_0.append(a); all_1.append(b)
                m0, m1 = float(np.mean([p[0] for p in pairs])), float(np.mean([p[1] for p in pairs]))
                ax.plot([0, 1], [m0, m1], color=col, lw=2.4, marker="o", ms=5.5,
                        markeredgecolor="#222222", markeredgewidth=0.5, zorder=4)
            g0, g1 = float(np.mean(all_0)), float(np.mean(all_1))
            ax.text(0.5, 0.94, f"{g0:.2f} → {g1:.2f}  (Δ = {g1 - g0:+.2f})",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.8,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#DDDDDD", alpha=0.92))
            ax.set_title(titles[col_i], fontweight="bold", loc="left")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["init", "trained"])
            ax.set_xlim(-0.22, 1.22); ax.set_ylim(*ylim); ax.grid(True, axis="y", alpha=0.22)

        ax = axs[row_i, 2]
        r_pairs = [(r[f"{metric}_all_0"], r[f"{metric}_all_1"]) for r in relu]
        r_pairs = [(a, b) for a, b in r_pairs if np.isfinite(a) and np.isfinite(b)]
        for a, b in r_pairs:
            jit = rng.uniform(-0.04, 0.04)
            ax.plot([0 + jit, 1 + jit], [a, b], color="#333333", alpha=0.30, lw=1.1, zorder=1)
        r0, r1 = float(np.mean([p[0] for p in r_pairs])), float(np.mean([p[1] for p in r_pairs]))
        ax.plot([0, 1], [r0, r1], color="#111111", lw=2.8, marker="o", ms=6.2,
                markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        ax.text(0.5, 0.94, f"{r0:.2f} → {r1:.2f}  (Δ = {r1 - r0:+.2f})",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.8,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#DDDDDD", alpha=0.92))
        ax.set_title(f"{titles[2]} (n={len(r_pairs)})", fontweight="bold", loc="left")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["init", "trained"])
        ax.set_xlim(-0.22, 1.22); ax.set_ylim(*ylim); ax.grid(True, axis="y", alpha=0.22)
        axs[row_i, 0].set_ylabel(ylabel)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axs[1, :2], location="bottom", fraction=0.055, pad=0.08, aspect=34)
    cb.set_label("% Excitatory (E)   [thin = individual runs, bold = E/I ratio mean]", fontsize=9.2)
    cb.set_ticks([20, 30, 40, 50, 60, 70, 80, 90])

    fig.suptitle("50-DFA vocabularies (H = 80): True DFA selectivity beyond current character (k0)",
                 fontsize=11.6, fontweight="bold")
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


def main() -> None:
    t0 = time.time()
    vocabs = json.loads(SRC_JSON.read_text(encoding="utf-8"))["vocabs"]
    jobs = [(v, ef, H_SIZE) for ef in E_FRACS for v in vocabs] + [(v, None, H_SIZE) for v in vocabs]
    rows, relu_rows = [], []
    with ProcessPoolExecutor(max_workers=22) as ex:
        for fut in as_completed([ex.submit(eval_one, j) for j in jobs]):
            r = fut.result()
            (relu_rows if r["e_frac"] is None else rows).append(r)
    OUT_JSON.write_text(json.dumps({"dale": rows, "relu": relu_rows}, indent=2), encoding="utf-8")
    print(f"Finished {len(rows)} Dale + {len(relu_rows)} ReLU runs in {time.time()-t0:.1f}s")

    dale_t = [r for r in rows if r["tight_solved"]]
    relu_t = [r for r in relu_rows if r["tight_solved"]]
    for lbl, sub, k in [
        ("Dale E (tight)", dale_t, "e"),
        ("Dale I (tight)", dale_t, "i"),
        ("ReLU   (tight)", relu_t, "all"),
    ]:
        print(
            f"{lbl}: "
            f"SI_raw {np.mean([r[f'si_raw_{k}_0'] for r in sub]):.3f}->{np.mean([r[f'si_raw_{k}_1'] for r in sub]):.3f} | "
            f"SI_DFA|k0 {np.mean([r[f'si_wc_{k}_0'] for r in sub]):.3f}->{np.mean([r[f'si_wc_{k}_1'] for r in sub]):.3f} | "
            f"R2_k0 {np.mean([r[f'r2_k0_{k}_0'] for r in sub]):.3f}->{np.mean([r[f'r2_k0_{k}_1'] for r in sub]):.3f} | "
            f"dR2_DFA-k0 {np.mean([r[f'dr2_{k}_0'] for r in sub]):.3f}->{np.mean([r[f'dr2_{k}_1'] for r in sub]):.3f}"
        )
    plot_paired_2x3(rows, relu_rows)


if __name__ == "__main__":
    main()
