"""Sweep Dale's-law E/I ratio (0% to 100% E in 10% steps) across 10 exact 50-DFA vocabularies.

Uses the fast Numba CPU trainer (scripts/sweep/cpu_rnn.py) with H=80, lr=0.01, T_BPTT=16,
25,000 steps, matching scripts/sweep/run_sweeps_cpu.py. Also runs 10 unconstrained ReLU
controls (one per vocabulary).

Outputs:
  experiments/dale_ei_50dfa/results.json
  paper/figures/dale/fig_dale_ei_50dfa.jpg
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts" / "sweep"),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]

from cpu_rnn import forward, generate, train  # noqa: E402
from probe_utils import BURN, N_PROBE, build_stream_with_word_meta  # noqa: E402
from rnn.rnn_dyn import init_dale_weights, make_dale_signs  # noqa: E402
from trie_oracle import empirical_oracle_cc  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402

OUT_DIR = REPO / "experiments" / "dale_ei_50dfa"
OUT_JSON = OUT_DIR / "results.json"
OUT_FIG = REPO / "paper" / "figures" / "dale" / "fig_dale_ei_50dfa.jpg"

ALPHABET = list("abcdefghiklmnoprstuv")
DFA_TARGET = 50
N_VOCABS = 10
H_SIZE = 80
E_FRACS = [round(0.1 * k, 1) for k in range(0, 11)]  # 0.0 .. 1.0
LR = 0.01
T_BPTT = 16
TOTAL_STEPS = 25_000
EVAL_EVERY = 500
GEN_LEN = 800
TARGET_ACC = 0.97


def build_50dfa_vocabs(n_vocabs: int = N_VOCABS, target: int = DFA_TARGET, seed: int = 202650) -> list[dict]:
    rng = random.Random(seed)
    found: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    attempts = 0
    while len(found) < n_vocabs:
        attempts += 1
        if attempts > 50_000:
            raise RuntimeError(f"Could not find {n_vocabs} vocabularies with DFA={target}")
        nw = max(2, int(round(target / 3.8)) + rng.randint(-3, 4))
        words: list[str] = []
        while len(words) < nw:
            w = "".join(rng.choices(ALPHABET, k=rng.choice((4, 5, 6))))
            if any(w.startswith(u) or u.startswith(w) for u in words):
                continue
            words.append(w)
        wt = tuple(sorted(words))
        if wt in seen:
            continue
        if len(build_minimized_vocabulary_automaton(list(wt)).dfa.states) == target:
            seen.add(wt)
            found.append(list(wt))
    vocabs = []
    for vid, words in enumerate(found):
        chars = sorted(set("".join(words)))
        trie_n = len(set(w[:i] for w in words for i in range(1, len(w) + 1)))
        vocabs.append({
            "vid": vid,
            "dfa_n": target,
            "trie_n": trie_n,
            "n_words": len(words),
            "words": words,
            "chars": chars,
        })
    return vocabs


def word_accuracy(text: str, words: list[str]) -> float:
    wset, lens = set(words), sorted({len(w) for w in words})
    dp = [0] * (len(text) + 1)
    for i in range(1, len(text) + 1):
        dp[i] = max([dp[i - 1]] + [dp[i - n] + n for n in lens if n <= i and text[i - n:i] in wset])
    return dp[-1] / max(len(text), 1)


def char_stream(words: list[str], c2i: dict[str, int], seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_draw = n // max(min(len(w) for w in words), 1) + 32
    txt = "".join(words[i] for i in rng.integers(0, len(words), size=n_draw))
    return np.array([c2i[c] for c in txt[:n]], np.int64)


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


def cv_cc_lda(X: np.ndarray, y: np.ndarray) -> float:
    from collections import Counter
    cnt = Counter(y.tolist())
    keep = np.array([cnt[v] >= 3 for v in y], dtype=bool)
    if keep.sum() < 20:
        return float("nan")
    X, y = X[keep], y[keep]
    nonconst = X.std(axis=0) > 1e-10
    if not nonconst.any():
        return 0.0
    X = X[:, nonconst]
    classes = np.unique(y)
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y)
    hits = 0
    for tr, te in StratifiedKFold(n_splits=3, shuffle=True, random_state=0).split(X, yi):
        nc = X[tr].std(axis=0) > 1e-10
        if not nc.any():
            return 0.0
        try:
            clf = LinearDiscriminantAnalysis().fit(X[tr][:, nc], yi[tr])
        except (IndexError, ValueError, np.linalg.LinAlgError):
            try:
                clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X[tr][:, nc], yi[tr])
            except Exception:
                return float("nan")
        hits += int((clf.predict(X[te][:, nc]) == yi[te]).sum())
    ch = 1.0 / len(classes)
    return float((hits / len(yi) - ch) / (1.0 - ch))


def run_one(job: tuple[dict, float | None, int]) -> dict:
    v, e_frac, H = job
    vid, words, chars = v["vid"], v["words"], v["chars"]
    V = len(chars)
    c2i = {c: i for i, c in enumerate(chars)}
    dale = e_frac is not None

    # Probe stream & labels
    lab, *_ = build_stream_with_word_meta(words, N_PROBE, BURN, seed=100 + vid)
    probe_seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(probe_seq) - 1
    T_idx = np.arange(BURN, L)
    dfa_raw = [str(x) for x in lab["dfa"][BURN:L]]
    pref_raw = [str(x) for x in lab["prefix"][BURN:L]]
    ys = {
        "dfa": np.unique(np.array(dfa_raw), return_inverse=True)[1],
        "prefix": np.unique(np.array(pref_raw), return_inverse=True)[1],
        "k0": probe_seq[T_idx],
        "k1": probe_seq[T_idx - 1],
        "k2": probe_seq[T_idx - 2],
    }

    seed = 500_000 + vid * 1000 + H
    rng = np.random.default_rng(seed)
    if dale:
        signs = make_dale_signs(H, e_frac)
        Wxh, Whh, Why = init_dale_weights(H, V, signs, rng=rng)
        n_exc = int((signs > 0).sum())
        exc = signs > 0
        inh = signs < 0
    else:
        Wxh = rng.standard_normal((H, V)) * 0.01
        Whh = rng.standard_normal((H, H)) * 0.01
        Why = rng.standard_normal((V, H)) * 0.01
        n_exc = 0
        exc = np.ones(H, dtype=bool)
        inh = np.zeros(H, dtype=bool)

    Wxh = np.ascontiguousarray(Wxh, np.float32)
    Whh = np.ascontiguousarray(Whh, np.float32)
    Why = np.ascontiguousarray(Why, np.float32)
    bh = np.zeros(H, np.float32)
    by = np.zeros(V, np.float32)
    h = np.zeros(H, np.float32)

    stream = char_stream(words, c2i, 30_000 + vid * 1000 + H, TOTAL_STEPS * T_BPTT + 1)
    rng_gen = np.random.default_rng(seed + 1)
    x0 = chars.index(words[0][0])

    X0, ce0 = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, True)
    X0 = X0.astype(np.float64)

    ce_curve, err_curve = [float(ce0)], []
    ids0 = generate(Wxh, Whh, Why, bh, by, x0, rng_gen.random(GEN_LEN), True)
    err_curve.append(1.0 - word_accuracy("".join(chars[i] for i in ids0), words))
    iters_to_solve = None

    for step in range(EVAL_EVERY, TOTAL_STEPS + 1, EVAL_EVERY):
        train(Wxh, Whh, Why, bh, by, h, stream, LR, step - EVAL_EVERY, EVAL_EVERY, T_BPTT, n_exc, True, dale)
        _, ce = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, True)
        ids = generate(Wxh, Whh, Why, bh, by, x0, rng_gen.random(GEN_LEN), True)
        acc = word_accuracy("".join(chars[i] for i in ids), words)
        ce_curve.append(float(ce))
        err_curve.append(1.0 - acc)
        if iters_to_solve is None and acc >= TARGET_ACC:
            iters_to_solve = int(step)

    X1, ce1 = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, True)
    X1 = X1.astype(np.float64)
    finite = bool(np.isfinite(X1).all() and np.isfinite(Whh).all())

    row: dict = {
        "vid": vid,
        "dfa_n": v["dfa_n"],
        "trie_n": v["trie_n"],
        "n_words": v["n_words"],
        "H": H,
        "e_frac": e_frac,
        "n_exc": int(exc.sum()),
        "n_inh": int(inh.sum()),
        "finite": finite,
        "solved": iters_to_solve is not None,
        "tight_solved": (iters_to_solve is not None) and (err_curve[-1] <= 0.03),
        "iters_to_solve": iters_to_solve,
        "final_word_err": float(err_curve[-1]),
        "best_word_err": float(min(err_curve)),
        "final_val_ce": float(ce1),
        "prefix_oracle": float(empirical_oracle_cc(dfa_raw, pref_raw)),
    }

    if not finite:
        return row

    for tag, X in [("0", X0), ("1", X1)]:
        row[f"zero_frac_{tag}"] = float(np.mean(X <= 1e-8))
        row[f"zero_frac_e_{tag}"] = float(np.mean(X[:, exc] <= 1e-8)) if exc.any() else float("nan")
        row[f"zero_frac_i_{tag}"] = float(np.mean(X[:, inh] <= 1e-8)) if inh.any() else float("nan")
        row[f"dead_frac_{tag}"] = float(np.mean(X.max(axis=0) <= 1e-8))
        row[f"mean_rate_{tag}"] = float(np.mean(X))
        row[f"mean_rate_e_{tag}"] = float(np.mean(X[:, exc])) if exc.any() else float("nan")
        row[f"mean_rate_i_{tag}"] = float(np.mean(X[:, inh])) if inh.any() else float("nan")

    for tk, y in ys.items():
        s0 = unit_si_vec(X0, y)
        s1 = unit_si_vec(X1, y)
        row[f"si_{tk}_0"] = float(np.nanmean(s0))
        row[f"si_{tk}_1"] = float(np.nanmean(s1))
        row[f"dsi_{tk}"] = float(np.nanmean(s1) - np.nanmean(s0))
        if exc.any():
            row[f"si_{tk}_e_0"] = float(np.nanmean(s0[exc]))
            row[f"si_{tk}_e_1"] = float(np.nanmean(s1[exc]))
            row[f"dsi_{tk}_e"] = float(np.nanmean(s1[exc]) - np.nanmean(s0[exc]))
        else:
            row[f"si_{tk}_e_0"] = row[f"si_{tk}_e_1"] = row[f"dsi_{tk}_e"] = float("nan")
        if inh.any():
            row[f"si_{tk}_i_0"] = float(np.nanmean(s0[inh]))
            row[f"si_{tk}_i_1"] = float(np.nanmean(s1[inh]))
            row[f"dsi_{tk}_i"] = float(np.nanmean(s1[inh]) - np.nanmean(s0[inh]))
        else:
            row[f"si_{tk}_i_0"] = row[f"si_{tk}_i_1"] = row[f"dsi_{tk}_i"] = float("nan")
        row[f"hi80_{tk}_1"] = float(np.nanmean(s1 > 0.8)) * 100.0
        row[f"hi80_{tk}_e_1"] = float(np.nanmean(s1[exc] > 0.8)) * 100.0 if exc.any() else float("nan")
        row[f"hi80_{tk}_i_1"] = float(np.nanmean(s1[inh] > 0.8)) * 100.0 if inh.any() else float("nan")

    # Dimensionality (d90, PR)
    Xc = X1 - X1.mean(axis=0, keepdims=True)
    svals = np.linalg.svd(Xc, compute_uv=False)
    ev = svals ** 2
    ev_sum = ev.sum()
    if ev_sum > 1e-12:
        row["d90"] = int(np.searchsorted(np.cumsum(ev) / ev_sum, 0.90) + 1)
        row["pr"] = float((ev_sum ** 2) / np.sum(ev ** 2))
    else:
        row["d90"] = 0
        row["pr"] = 0.0

    # Per-unit RMS Euclidean distance margin
    sl = slice(0, 600)
    Xs = X1[sl]
    D = np.sqrt(np.mean((Xs[:, None, :] - Xs[None, :, :]) ** 2, axis=2))
    iu, ju = np.triu_indices(len(Xs), k=1)
    same_d = ys["dfa"][sl][iu] == ys["dfa"][sl][ju]
    same_p = ys["prefix"][sl][iu] == ys["prefix"][sl][ju]
    w_mask = same_d & (~same_p)
    row["rms_dfa_within"] = float(D[iu[w_mask], ju[w_mask]].mean()) if w_mask.any() else float("nan")
    row["rms_dfa_between"] = float(D[iu[~same_d], ju[~same_d]].mean())
    row["rms_dfa_margin"] = row["rms_dfa_between"] - row["rms_dfa_within"]

    # Linear decoding (3-fold LDA)
    for tk in ("dfa", "prefix", "k0", "k1", "k2"):
        row[f"lda_{tk}"] = cv_cc_lda(X1, ys[tk])

    row["rho_whh"] = float(np.max(np.abs(np.linalg.eigvals(Whh.astype(np.float64)))))
    return row


def plot_results(rows: list[dict], relu_rows: list[dict]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 3, figsize=(13.4, 7.6), facecolor="white", layout="constrained")
    xs = np.array([int(round(ef * 100)) for ef in E_FRACS])

    def agg(key: str, solved_only: bool = True):
        means, sems = [], []
        for ef in E_FRACS:
            sub = [r for r in rows if abs(r["e_frac"] - ef) < 1e-6 and r.get("finite", True)]
            if solved_only:
                sub = [r for r in sub if r["solved"]]
            vals = np.array([r.get(key, np.nan) for r in sub], dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                means.append(np.nan); sems.append(np.nan)
            else:
                means.append(float(np.mean(vals)))
                sems.append(float(np.std(vals) / np.sqrt(len(vals))))
        return np.array(means), np.array(sems)

    relu_sol = [r for r in relu_rows if r["solved"] and r.get("finite", True)]

    # A: Learning speed & solved rate
    ax = axs[0, 0]
    m_it, s_it = agg("iters_to_solve", solved_only=True)
    sol_pct = [100.0 * np.mean([r["solved"] for r in rows if abs(r["e_frac"] - ef) < 1e-6]) for ef in E_FRACS]
    tight_pct = [100.0 * np.mean([r["tight_solved"] for r in rows if abs(r["e_frac"] - ef) < 1e-6]) for ef in E_FRACS]
    ax.errorbar(xs, m_it, s_it, fmt="-o", color="#111111", lw=2.0, ms=5.5, capsize=3, label="steps to ≥97% acc")
    if relu_sol:
        ax.axhline(np.mean([r["iters_to_solve"] for r in relu_sol]), color="#4E79A7", ls="--", lw=1.4, label="unconstr. ReLU")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("steps to solve")
    ax.set_xticks(xs); ax.grid(True, alpha=0.22)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xs - 1.4, sol_pct, width=2.8, color="#2B8CBE", alpha=0.28, label="ever ≥97%")
    ax2.bar(xs + 1.4, tight_pct, width=2.8, color="#084081", alpha=0.22, label="final ≤3% err")
    ax2.set_ylabel("solved (%)", color="#2B8CBE"); ax2.set_ylim(0, 118); ax2.tick_params(axis="y", colors="#2B8CBE")
    ax.set_title("A. Learning speed & solved rate", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=8.0)

    # B: Single-unit DFA Selectivity Index (E, I, all, init)
    ax = axs[0, 1]
    for key, lbl, col, fmt in [
        ("si_dfa_e_1", "E units (trained)", "#D62728", "-o"),
        ("si_dfa_i_1", "I units (trained)", "#2B8CBE", "-s"),
        ("si_dfa_1",   "all (trained)",     "#111111", "-^"),
        ("si_dfa_0",   "all (init)",        "#888888", ":o"),
    ]:
        m, s = agg(key)
        ax.errorbar(xs, m, s, fmt=fmt, color=col, lw=1.8, ms=4.8, capsize=2.5, label=lbl)
    if relu_sol:
        ax.axhline(np.mean([r["si_dfa_1"] for r in relu_sol]), color="#666666", ls="--", lw=1.3, label="ReLU trained")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("mean DFA-state SI")
    ax.set_xticks(xs); ax.set_ylim(0.20, 0.96); ax.grid(True, alpha=0.22)
    ax.set_title("B. Single-unit DFA selectivity (SI)", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=7.8, ncol=2)

    # C: High-selectivity units (SI > 0.8)
    ax = axs[0, 2]
    for key, lbl, col, fmt in [
        ("hi80_dfa_e_1", "E units",   "#D62728", "-o"),
        ("hi80_dfa_i_1", "I units",   "#2B8CBE", "-s"),
        ("hi80_dfa_1",   "all units", "#111111", "-^"),
    ]:
        m, s = agg(key)
        ax.errorbar(xs, m / 100.0, s / 100.0, fmt=fmt, color=col, lw=1.8, ms=4.8, capsize=2.5, label=lbl)
    if relu_sol:
        ax.axhline(np.mean([r["hi80_dfa_1"] for r in relu_sol]) / 100.0, color="#666666", ls="--", lw=1.3, label="ReLU")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("fraction of units with SI > 0.8")
    ax.set_xticks(xs); ax.set_ylim(-0.02, 0.92); ax.grid(True, alpha=0.22)
    ax.set_title("C. High-selectivity fraction (SI > 0.8)", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=8.0)

    # D: ReLU sparsity & dead units
    ax = axs[1, 0]
    for key, lbl, col, fmt in [
        ("zero_frac_e_1", "E silent frac",  "#D62728", "-o"),
        ("zero_frac_i_1", "I silent frac",  "#2B8CBE", "-s"),
        ("zero_frac_1",   "all silent frac","#111111", "-^"),
        ("dead_frac_1",   "dead units",     "#9467bd", "--d"),
    ]:
        m, s = agg(key)
        ax.errorbar(xs, m * 100.0, s * 100.0, fmt=fmt, color=col, lw=1.8, ms=4.8, capsize=2.5, label=lbl)
    if relu_sol:
        ax.axhline(np.mean([r["zero_frac_1"] for r in relu_sol]) * 100.0, color="#666666", ls=":", lw=1.3, label="ReLU silent")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("fraction (%)")
    ax.set_xticks(xs); ax.set_ylim(-2, 95); ax.grid(True, alpha=0.22)
    ax.set_title("D. ReLU sparsity & dead units", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8, ncol=2)

    # E: Intrinsic dimensionality & DFA margin
    ax = axs[1, 1]
    m_d90, s_d90 = agg("d90")
    m_pr, s_pr = agg("pr")
    ax.errorbar(xs, m_d90, s_d90, fmt="-o", color="#111111", lw=1.9, ms=5, capsize=2.5, label="d90 (PCs)")
    ax.errorbar(xs, m_pr, s_pr, fmt="-s", color="#7B3294", lw=1.9, ms=5, capsize=2.5, label="PR")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("dimensionality")
    ax.set_xticks(xs); ax.grid(True, alpha=0.22)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    m_mg, s_mg = agg("rms_dfa_margin")
    ax2.errorbar(xs, m_mg, s_mg, fmt="--^", color="#238443", lw=1.8, ms=5, capsize=2.5, label="DFA RMS margin")
    ax2.set_ylabel("DFA RMS margin (d_bet − d_win)", color="#238443")
    ax2.tick_params(axis="y", colors="#238443")
    ax.set_title("E. Dimensionality & DFA margin", fontweight="bold", loc="left")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", loc="lower right", fontsize=7.8)

    # F: Linear decoding (3-fold LDA)
    ax = axs[1, 2]
    for key, lbl, col, fmt in [
        ("lda_dfa",    "min. DFA",       "#111111", "-o"),
        ("lda_prefix", "prefix (exact)", "#7B3294", "-s"),
        ("lda_k0",     "0 back (cur)",   "#66BD63", "-^"),
        ("lda_k1",     "1 back",         "#238443", "-v"),
        ("lda_k2",     "2 back",         "#2B8CBE", "-d"),
    ]:
        m, s = agg(key)
        ax.errorbar(xs, m, s, fmt=fmt, color=col, lw=1.8, ms=4.8, capsize=2.5, label=lbl)
    oracle_p = float(np.mean([r["prefix_oracle"] for r in rows if "prefix_oracle" in r]))
    ax.axhline(oracle_p, color="#7B3294", ls=":", lw=1.4, label="prefix DFA oracle")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("linear decoding (chance-corr.)")
    ax.set_xticks(xs); ax.set_ylim(0.25, 1.06); ax.grid(True, alpha=0.22)
    ax.set_title("F. Linear decoding (3-fold LDA)", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=7.8, ncol=2)

    fig.suptitle(f"50-DFA vocabularies (n={N_VOCABS}): Dale's-law E/I ratio sweep (H = {H_SIZE}, 25k steps, solved runs)",
                 fontsize=11.6, fontweight="bold")
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=22)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.plot_only and OUT_JSON.exists():
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        rows, relu_rows = data["dale"], data["relu"]
    else:
        t0 = time.time()
        vocabs = build_50dfa_vocabs()
        print(f"Built {len(vocabs)} exact 50-DFA vocabs (trie_n={[v['trie_n'] for v in vocabs]}, "
              f"n_words={[v['n_words'] for v in vocabs]}) in {time.time()-t0:.1f}s", flush=True)
        jobs = [(v, ef, H_SIZE) for ef in E_FRACS for v in vocabs] + [(v, None, H_SIZE) for v in vocabs]
        rows, relu_rows = [], []
        done = 0
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            futs = [ex.submit(run_one, j) for j in jobs]
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                if r["e_frac"] is None:
                    relu_rows.append(r)
                else:
                    rows.append(r)
                if done % 20 == 0 or done == len(jobs):
                    print(f"  progress: {done}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)
        rows.sort(key=lambda r: (r["e_frac"], r["vid"]))
        relu_rows.sort(key=lambda r: r["vid"])
        OUT_JSON.write_text(json.dumps({"vocabs": vocabs, "dale": rows, "relu": relu_rows}, indent=2), encoding="utf-8")
        print(f"Saved {OUT_JSON} ({len(rows)} Dale + {len(relu_rows)} ReLU runs) in {time.time()-t0:.1f}s")

    # Print summary tables
    hdr = (f"{'E%':>4} {'Solv':>6} {'Tigh':>6} {'Iter':>6} {'Err':>6} {'dSI_d':>7} {'SI_E':>6} {'SI_I':>6} "
           f"{'HI80E':>6} {'HI80I':>6} {'ZeroE':>6} {'ZeroI':>6} {'Dead%':>6} {'d90':>5} {'PR':>5} {'Marg':>6} {'LDA_d':>6} {'LDA_p':>6}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for ef in E_FRACS:
        sub = [r for r in rows if abs(r["e_frac"] - ef) < 1e-6]
        n_sol = sum(r["solved"] for r in sub)
        n_tgh = sum(r["tight_solved"] for r in sub)
        sol = [r for r in sub if r["solved"] and r.get("finite", True)]
        ref = sol or [r for r in sub if r.get("finite", True)]
        m = lambda k: float(np.nanmean([r.get(k, np.nan) for r in ref])) if any(np.isfinite(r.get(k, np.nan)) for r in ref) else float("nan")
        it_m = float(np.mean([r["iters_to_solve"] for r in sol])) if sol else float("nan")
        print(
            f"{int(round(ef*100)):>3}% {n_sol:>2}/{len(sub):<2}  {n_tgh:>2}/{len(sub):<2}  "
            f"{it_m:>6.0f} {np.mean([r['final_word_err'] for r in sub]):>6.3f} "
            f"{m('dsi_dfa'):>+7.3f} {m('si_dfa_e_1'):>6.3f} {m('si_dfa_i_1'):>6.3f} "
            f"{m('hi80_dfa_e_1'):>5.1f}% {m('hi80_dfa_i_1'):>5.1f}% "
            f"{m('zero_frac_e_1')*100:>5.1f}% {m('zero_frac_i_1')*100:>5.1f}% "
            f"{m('dead_frac_1')*100:>5.1f}% "
            f"{m('d90'):>5.1f} {m('pr'):>5.1f} {m('rms_dfa_margin'):>6.3f} "
            f"{m('lda_dfa'):>6.3f} {m('lda_prefix'):>6.3f}"
        )
    if relu_rows:
        sol = [r for r in relu_rows if r["solved"] and r.get("finite", True)]
        ref = sol or relu_rows
        m = lambda k: float(np.nanmean([r.get(k, np.nan) for r in ref]))
        it_m = float(np.mean([r["iters_to_solve"] for r in sol])) if sol else float("nan")
        print("-" * len(hdr))
        print(
            f"{'ReLU':>4} {len(sol):>2}/{len(relu_rows):<2}  {sum(r['tight_solved'] for r in relu_rows):>2}/{len(relu_rows):<2}  "
            f"{it_m:>6.0f} {np.mean([r['final_word_err'] for r in relu_rows]):>6.3f} "
            f"{m('dsi_dfa'):>+7.3f} {m('si_dfa_1'):>6.3f} {'  nan':>6} "
            f"{m('hi80_dfa_1'):>5.1f}% {'  nan':>6} "
            f"{m('zero_frac_1')*100:>5.1f}% {'  nan':>6} "
            f"{m('dead_frac_1')*100:>5.1f}% "
            f"{m('d90'):>5.1f} {m('pr'):>5.1f} {m('rms_dfa_margin'):>6.3f} "
            f"{m('lda_dfa'):>6.3f} {m('lda_prefix'):>6.3f}"
        )
    plot_results(rows, relu_rows)


if __name__ == "__main__":
    main()
