"""2D sweep of minimal DFA size (10..100, step 10) x Dale's-law E/I ratio (10%..100% E, step 10%)
at fixed H = 100 (so E% == N_E), with 4 distinct artificial vocabularies per DFA size (400 Dale
runs + 40 unconstrained ReLU controls = 440 runs total).

Uses the Numba CPU trainer (scripts/sweep/cpu_rnn.py) with lr=0.01, T_BPTT=16, 25,000 steps.

Outputs:
  experiments/dale_ei_x_dfa_h100/results.json
  paper/figures/dale/fig_dale_ei_x_dfa_h100.jpg
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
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
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402

OUT_DIR = REPO / "experiments" / "dale_ei_x_dfa_h100"
OUT_JSON = OUT_DIR / "results.json"
OUT_FIG = REPO / "paper" / "figures" / "dale" / "fig_dale_ei_x_dfa_h100.jpg"

ALPHABET = list("abcdefghiklmnoprstuv")
DFA_SIZES = list(range(10, 101, 10))                 # 10, 20, ..., 100
E_FRACS = [round(0.1 * k, 1) for k in range(1, 11)]  # 0.1 .. 1.0 (N_E = 10..100 at H=100)
N_REPS = 4
H_SIZE = 100
LR = 0.01
T_BPTT = 16
TOTAL_STEPS = 25_000
EVAL_EVERY = 500
GEN_LEN = 800
TARGET_ACC = 0.97


def build_vocab_bank(dfa_sizes: list[int] = DFA_SIZES, n_reps: int = N_REPS, seed: int = 2026100) -> list[dict]:
    rng = random.Random(seed)
    found: dict[int, list[list[str]]] = {d: [] for d in dfa_sizes}
    seen: set[tuple[str, ...]] = set()
    for target in dfa_sizes:
        attempts = 0
        while len(found[target]) < n_reps:
            attempts += 1
            if attempts > 40_000:
                raise RuntimeError(f"Could not find {n_reps} vocabularies for DFA={target}")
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
            d = len(build_minimized_vocabulary_automaton(list(wt)).dfa.states)
            if d in found and len(found[d]) < n_reps:
                seen.add(wt)
                found[d].append(list(wt))
    vocabs = []
    for d in dfa_sizes:
        for rep, words in enumerate(found[d]):
            chars = sorted(set("".join(words)))
            trie_n = len(set(w[:i] for w in words for i in range(1, len(w) + 1)))
            vocabs.append({
                "vid": len(vocabs),
                "dfa_n": d,
                "rep": rep,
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

    lab, *_ = build_stream_with_word_meta(words, N_PROBE, BURN, seed=100 + vid)
    probe_seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(probe_seq) - 1
    dfa_raw = [str(x) for x in lab["dfa"][BURN:L]]
    pref_raw = [str(x) for x in lab["prefix"][BURN:L]]
    y_dfa = np.unique(np.array(dfa_raw), return_inverse=True)[1]
    y_pref = np.unique(np.array(pref_raw), return_inverse=True)[1]

    seed = 700_000 + vid * 1000 + H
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

    stream = char_stream(words, c2i, 40_000 + vid * 1000 + H, TOTAL_STEPS * T_BPTT + 1)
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

    X1, ce1 = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, True)
    X1 = X1.astype(np.float64)
    finite = bool(np.isfinite(X1).all() and np.isfinite(Whh).all())

    row: dict = {
        "vid": vid,
        "dfa_n": v["dfa_n"],
        "rep": v["rep"],
        "trie_n": v["trie_n"],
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
    }
    if not finite:
        return row

    row["zero_frac_1"] = float(np.mean(X1 <= 1e-8))
    row["zero_frac_e_1"] = float(np.mean(X1[:, exc] <= 1e-8)) if exc.any() else float("nan")
    row["zero_frac_i_1"] = float(np.mean(X1[:, inh] <= 1e-8)) if inh.any() else float("nan")
    row["dead_frac_1"] = float(np.mean(X1.max(axis=0) <= 1e-8))

    s0 = unit_si_vec(X0, y_dfa)
    s1 = unit_si_vec(X1, y_dfa)
    row["si_dfa_0"] = float(np.nanmean(s0))
    row["si_dfa_1"] = float(np.nanmean(s1))
    row["dsi_dfa"] = float(np.nanmean(s1) - np.nanmean(s0))
    row["si_dfa_e_1"] = float(np.nanmean(s1[exc])) if exc.any() else float("nan")
    row["si_dfa_i_1"] = float(np.nanmean(s1[inh])) if inh.any() else float("nan")
    row["dsi_dfa_e"] = float(np.nanmean(s1[exc]) - np.nanmean(s0[exc])) if exc.any() else float("nan")
    row["dsi_dfa_i"] = float(np.nanmean(s1[inh]) - np.nanmean(s0[inh])) if inh.any() else float("nan")
    row["hi80_dfa_1"] = float(np.nanmean(s1 > 0.8))
    row["hi80_dfa_e_1"] = float(np.nanmean(s1[exc] > 0.8)) if exc.any() else float("nan")
    row["hi80_dfa_i_1"] = float(np.nanmean(s1[inh] > 0.8)) if inh.any() else float("nan")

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

    sl = slice(0, 600)
    Xs = X1[sl]
    D = np.sqrt(np.mean((Xs[:, None, :] - Xs[None, :, :]) ** 2, axis=2))
    iu, ju = np.triu_indices(len(Xs), k=1)
    same_d = y_dfa[sl][iu] == y_dfa[sl][ju]
    same_p = y_pref[sl][iu] == y_pref[sl][ju]
    w_mask = same_d & (~same_p)
    row["rms_dfa_within"] = float(D[iu[w_mask], ju[w_mask]].mean()) if w_mask.any() else float("nan")
    row["rms_dfa_between"] = float(D[iu[~same_d], ju[~same_d]].mean())
    row["rms_dfa_margin"] = row["rms_dfa_between"] - row["rms_dfa_within"]
    row["lda_dfa"] = cv_cc_lda(X1, y_dfa)
    return row


def grid_mat(rows: list[dict], key: str, mode: str = "tight_mean") -> np.ndarray:
    M = np.full((len(DFA_SIZES), len(E_FRACS)), np.nan)
    for r_i, d in enumerate(DFA_SIZES):
        for c_i, ef in enumerate(E_FRACS):
            sub = [r for r in rows if r["dfa_n"] == d and abs(r["e_frac"] - ef) < 1e-6]
            if not sub:
                continue
            if mode == "tight_rate":
                M[r_i, c_i] = np.mean([r["tight_solved"] for r in sub])
            elif mode == "solved_rate":
                M[r_i, c_i] = np.mean([r["solved"] for r in sub])
            elif mode == "solved_log_iters":
                vals = [np.log10(r["iters_to_solve"]) for r in sub if r["solved"] and r["iters_to_solve"]]
                M[r_i, c_i] = float(np.median(vals)) if vals else np.nan
            elif mode == "tight_mean":
                vals = [r.get(key, np.nan) for r in sub if r["tight_solved"] and np.isfinite(r.get(key, np.nan))]
                M[r_i, c_i] = float(np.mean(vals)) if vals else np.nan
    return M


def plot_results(rows: list[dict], relu_rows: list[dict], H: int = H_SIZE, out_fig: Path = OUT_FIG) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 3, figsize=(13.8, 8.2), facecolor="white", layout="constrained")
    e_labels = [f"{int(round(ef*100))}" for ef in E_FRACS]
    d_labels = [f"{int(round(100 * d / H))}%" for d in DFA_SIZES]

    def draw_map(ax, M, title, cmap, vmin, vmax, cblbl, fmt=None):
        cmap_obj = plt.get_cmap(cmap).copy()
        cmap_obj.set_bad("#E6E6E6")
        im = ax.imshow(M, origin="lower", aspect="auto", cmap=cmap_obj, vmin=vmin, vmax=vmax, interpolation="nearest")
        # Line where N_E = DFA: at col j, N_E = E_FRACS[j] * H; row index for d is (d - 10)/10
        xs_line = np.linspace(-0.5, len(E_FRACS) - 0.5, 100)
        ef_line = 0.1 + 0.1 * xs_line
        y_ne_eq_dfa = (ef_line * H - 10.0) / 10.0
        m_in = (y_ne_eq_dfa >= -0.5) & (y_ne_eq_dfa <= len(DFA_SIZES) - 0.5)
        ax.plot(xs_line[m_in], y_ne_eq_dfa[m_in], color="#D62728", ls="--", lw=1.4, label="N_E = DFA")
        # Horizontal line where DFA = H (100% of H)
        y_h = (H - 10.0) / 10.0
        if -0.5 <= y_h <= len(DFA_SIZES) - 0.5:
            ax.axhline(y_h, color="#111111", ls=":", lw=1.3, alpha=0.85)
        ax.set_xticks(range(len(E_FRACS))); ax.set_xticklabels(e_labels, fontsize=8.4)
        ax.set_yticks(range(len(DFA_SIZES))); ax.set_yticklabels(d_labels, fontsize=8.4)
        ax.set_xlabel(f"% Excitatory (H = {H})")
        ax.set_ylabel(f"DFA states (% of H = {H})")
        ax.set_title(title, fontweight="bold", loc="left", fontsize=10.4)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(cblbl, fontsize=8.8)
        if fmt:
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if np.isfinite(M[i, j]):
                        val = M[i, j]
                        norm_v = (val - vmin) / max(vmax - vmin, 1e-9)
                        tc = "white" if (norm_v < 0.35 or norm_v > 0.85) else "#111111"
                        ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=6.5, color=tc)

    M_tight = grid_mat(rows, "", "tight_rate")
    M_it = grid_mat(rows, "", "solved_log_iters")
    M_sie = grid_mat(rows, "si_dfa_e_1", "tight_mean")
    M_sii = grid_mat(rows, "si_dfa_i_1", "tight_mean")
    M_hi_e = grid_mat(rows, "hi80_dfa_e_1", "tight_mean")
    M_d90 = grid_mat(rows, "d90", "tight_mean")

    draw_map(axs[0, 0], M_tight * 100.0, "A. Tightly solved (final err ≤ 3%)", "YlGnBu", 0, 100, "solved (%)", "{:.0f}")
    draw_map(axs[0, 1], M_it, "B. Learning time (log10 steps)", "viridis_r", 3.0, 4.4, "log10(steps)", "{:.1f}")
    draw_map(axs[0, 2], M_sie, "C. E-unit DFA selectivity (SI_E)", "Reds", 0.55, 0.90, "mean SI_E", "{:.2f}")
    draw_map(axs[1, 0], M_sii, "D. I-unit DFA selectivity (SI_I)", "Blues", 0.35, 0.85, "mean SI_I", "{:.2f}")
    draw_map(axs[1, 1], M_hi_e, "E. Fraction of E units with SI > 0.8", "Reds", 0.20, 0.80, "frac E (SI>0.8)", "{:.2f}")
    draw_map(axs[1, 2], M_d90, "F. Intrinsic dimensionality (d90)", "magma", 4.0, 24.0, "d90 (PCs)", "{:.0f}")

    pct_lo, pct_hi = int(round(100 * DFA_SIZES[0] / H)), int(round(100 * DFA_SIZES[-1] / H))
    fig.suptitle(
        f"H = {H}: DFA / H ({pct_lo}%–{pct_hi}%) × Dale's-law E/I ratio (10%–100% E, 4 vocabs/cell; red dashed = N_E=DFA, black dotted = DFA=H)",
        fontsize=11.0, fontweight="bold",
    )
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=220, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {out_fig}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--H", type=int, default=H_SIZE)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()

    H = a.H
    out_dir = REPO / "experiments" / f"dale_ei_x_dfa_h{H}"
    out_json = out_dir / "results.json"
    out_fig = REPO / "paper" / "figures" / "dale" / f"fig_dale_ei_x_dfa_h{H}.jpg"
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.plot_only and out_json.exists():
        data = json.loads(out_json.read_text(encoding="utf-8"))
        rows, relu_rows = data["dale"], data["relu"]
    else:
        t0 = time.time()
        # Reuse cached 40 vocabularies from H=100 run if present
        if OUT_JSON.exists():
            vocabs = json.loads(OUT_JSON.read_text(encoding="utf-8"))["vocabs"]
            print(f"Reused {len(vocabs)} cached vocabularies across DFA {DFA_SIZES}", flush=True)
        else:
            vocabs = build_vocab_bank()
            print(f"Built {len(vocabs)} vocabularies across DFA {DFA_SIZES} in {time.time()-t0:.1f}s", flush=True)
        jobs = [(v, ef, H) for ef in E_FRACS for v in vocabs] + [(v, None, H) for v in vocabs]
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
                if done % 50 == 0 or done == len(jobs):
                    print(f"  progress: {done}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)
        rows.sort(key=lambda r: (r["dfa_n"], r["e_frac"], r["rep"]))
        relu_rows.sort(key=lambda r: (r["dfa_n"], r["rep"]))
        out_json.write_text(json.dumps({"vocabs": vocabs, "dale": rows, "relu": relu_rows}, indent=2), encoding="utf-8")
        print(f"Saved {out_json} ({len(rows)} Dale + {len(relu_rows)} ReLU runs) in {time.time()-t0:.1f}s")

    # Print marginal summary by E% across all 10 DFA sizes (40 runs per E%)
    print(f"\nMarginal summary by E% across all DFA sizes 10..100 (40 runs per E%, H={H}):")
    print(f"{'E%':>4} {'Ever':>6} {'Tight':>6} {'MaxDFA':>6} {'Max%H':>6} {'SI_E':>6} {'SI_I':>6} {'HI80E':>6} {'HI80I':>6} {'ZeroE':>6} {'ZeroI':>6} {'d90':>5} {'Marg':>6}")
    print("-" * 90)
    for ef in E_FRACS:
        sub = [r for r in rows if abs(r["e_frac"] - ef) < 1e-6]
        tgh = [r for r in sub if r["tight_solved"]]
        max_dfa = max((r["dfa_n"] for r in tgh), default=0)
        m = lambda k: float(np.nanmean([r.get(k, np.nan) for r in tgh])) if tgh and any(np.isfinite(r.get(k, np.nan)) for r in tgh) else float("nan")
        print(
            f"{int(round(ef*100)):>3}% {sum(r['solved'] for r in sub):>2}/40  {len(tgh):>2}/40  "
            f"{max_dfa:>6d} {int(round(100*max_dfa/H)):>5d}% {m('si_dfa_e_1'):>6.3f} {m('si_dfa_i_1'):>6.3f} "
            f"{m('hi80_dfa_e_1'):>6.2f} {m('hi80_dfa_i_1'):>6.2f} "
            f"{m('zero_frac_e_1'):>6.2f} {m('zero_frac_i_1'):>6.2f} "
            f"{m('d90'):>5.1f} {m('rms_dfa_margin'):>6.3f}"
        )
    if relu_rows:
        tgh = [r for r in relu_rows if r["tight_solved"]]
        max_dfa = max((r["dfa_n"] for r in tgh), default=0)
        m = lambda k: float(np.nanmean([r.get(k, np.nan) for r in tgh])) if tgh else float("nan")
        print("-" * 90)
        print(
            f"{'ReLU':>4} {sum(r['solved'] for r in relu_rows):>2}/40  {len(tgh):>2}/40  "
            f"{max_dfa:>6d} {int(round(100*max_dfa/H)):>5d}% {m('si_dfa_1'):>6.3f} {'  nan':>6} "
            f"{m('hi80_dfa_1'):>6.2f} {'  nan':>6} "
            f"{m('zero_frac_1'):>6.2f} {'  nan':>6} "
            f"{m('d90'):>5.1f} {m('rms_dfa_margin'):>6.3f}"
        )

    plot_results(rows, relu_rows, H=H, out_fig=out_fig)


if __name__ == "__main__":
    main()
