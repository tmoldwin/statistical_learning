"""Analyze the 7-word Dale's-law E/I ratio sweep (10% to 90% E in 10% steps).

Computes learning metrics, single-unit selectivity (SI, ΔSI, high-SI fraction for E and I),
activity sparsity, firing rates, intrinsic dimensionality (d90, PR), DFA separation margin
(per-unit RMS distance), and linear decoding (3-fold LDA for DFA, prefix, k0..k4).

Outputs:
  experiments/dale_ei_7word/analysis.json
  paper/figures/dale/fig_dale_ei_7word.jpg
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "paper_figures" / "lib")]

from probe_utils import BURN, N_PROBE, build_stream_with_word_meta  # noqa: E402
from rnn.rnn_dyn import hidden_activation, reconstruct_init_weights  # noqa: E402
from trie_oracle import empirical_oracle_cc  # noqa: E402

WORDS = ["ate", "cat", "hat", "plate", "plum", "slate", "slum"]
EXP_DIR = REPO / "experiments" / "dale_ei_7word"
RELU_DIR = REPO / "experiments" / "dale_7word_ns" / "relu"
OUT_JSON = EXP_DIR / "analysis.json"
OUT_FIG = REPO / "paper" / "figures" / "dale" / "fig_dale_ei_7word.jpg"
E_FRACS = [round(0.1 * k, 1) for k in range(0, 11)]
SEEDS = (1, 2, 3, 5, 7)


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


def cv_cc_lda(X: np.ndarray, y: np.ndarray) -> float:
    classes = np.unique(y)
    if len(classes) < 2:
        return float("nan")
    hits = 0
    for tr, te in StratifiedKFold(n_splits=3, shuffle=True, random_state=0).split(X, y):
        clf = LinearDiscriminantAnalysis().fit(X[tr], y[tr])
        hits += int((clf.predict(X[te]) == y[te]).sum())
    ch = 1.0 / len(classes)
    return float((hits / len(y) - ch) / (1.0 - ch))


def rollout(Wxh: np.ndarray, Whh: np.ndarray, bh: np.ndarray, seq: np.ndarray, burn: int) -> np.ndarray:
    H = bh.shape[0]
    h = np.zeros(H, dtype=np.float64)
    X = np.empty((len(seq) - burn, H), dtype=np.float64)
    for t in range(len(seq)):
        pre = Wxh[:, seq[t]] + Whh @ h + bh
        h = hidden_activation(pre, use_relu=True)
        if t >= burn:
            X[t - burn] = h
    return X


def eval_checkpoint(path: Path, e_frac: float | None, seed: int, lab: dict) -> dict:
    z = np.load(path, allow_pickle=True)
    chars = list(z["chars"])
    c2i = {c: i for i, c in enumerate(chars)}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    ys = {
        "dfa": np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)[1],
        "prefix": np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)[1],
        "k0": seq[T],
        "k1": seq[T - 1],
        "k2": seq[T - 2],
        "k3": seq[T - 3],
        "k4": seq[T - 4],
    }

    Wxh1 = z["weights_input_to_hidden"].astype(np.float64)
    Whh1 = z["weights_hidden_to_hidden"].astype(np.float64)
    bh1 = z["bias_hidden"].reshape(-1).astype(np.float64)
    H, V = Wxh1.shape
    dale = e_frac is not None
    if dale:
        sign = z["dale_sign"]
        exc = sign > 0
        inh = sign < 0
        Wxh0, Whh0, _ = reconstruct_init_weights(H, V, seed, dale_law=True, e_fraction=e_frac)
    else:
        exc = np.ones(H, dtype=bool)
        inh = np.zeros(H, dtype=bool)
        Wxh0, Whh0, _ = reconstruct_init_weights(H, V, seed, dale_law=False)
    bh0 = np.zeros(H, dtype=np.float64)

    X0 = rollout(Wxh0, Whh0, bh0, seq[:L], BURN)
    X1 = rollout(Wxh1, Whh1, bh1, seq[:L], BURN)

    its = z["metric_iterations"]
    err = z["metric_word_error_frac"]
    solved = len(err) >= 3 and bool(np.all(err[-3:] <= 0.03))

    row = {
        "e_frac": e_frac,
        "seed": seed,
        "n_exc": int(exc.sum()),
        "n_inh": int(inh.sum()),
        "solved": solved,
        "stop_iter": int(its[-1]),
        "final_word_err": float(err[-1]),
        "best_word_err": float(np.min(err)),
        "final_val_ce": float(z["metric_val_ce"][-1]),
    }

    # Sparsity, dead units, mean rate
    for tag, X in [("0", X0), ("1", X1)]:
        row[f"zero_frac_{tag}"] = float(np.mean(X <= 1e-8))
        row[f"zero_frac_e_{tag}"] = float(np.mean(X[:, exc] <= 1e-8)) if exc.any() else float("nan")
        row[f"zero_frac_i_{tag}"] = float(np.mean(X[:, inh] <= 1e-8)) if inh.any() else float("nan")
        row[f"dead_frac_{tag}"] = float(np.mean(X.max(axis=0) <= 1e-8))
        row[f"dead_frac_e_{tag}"] = float(np.mean(X[:, exc].max(axis=0) <= 1e-8)) if exc.any() else float("nan")
        row[f"dead_frac_i_{tag}"] = float(np.mean(X[:, inh].max(axis=0) <= 1e-8)) if inh.any() else float("nan")
        row[f"mean_rate_{tag}"] = float(np.mean(X))
        row[f"mean_rate_e_{tag}"] = float(np.mean(X[:, exc])) if exc.any() else float("nan")
        row[f"mean_rate_i_{tag}"] = float(np.mean(X[:, inh])) if inh.any() else float("nan")

    # Selectivity Index (SI)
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

    # Intrinsic dimensionality (d90, PR) on trained full state
    Xc = X1 - X1.mean(axis=0, keepdims=True)
    svals = np.linalg.svd(Xc, compute_uv=False)
    ev = svals ** 2
    ev_sum = ev.sum()
    if ev_sum > 1e-12:
        cum = np.cumsum(ev) / ev_sum
        row["d90"] = int(np.searchsorted(cum, 0.90) + 1)
        row["pr"] = float((ev_sum ** 2) / np.sum(ev ** 2))
    else:
        row["d90"] = 0
        row["pr"] = 0.0

    # Per-unit RMS Euclidean distance (DFA within vs between, excluding exact prefix repeats for within)
    sl = slice(0, 600)
    Xs = X1[sl]
    D = np.sqrt(np.mean((Xs[:, None, :] - Xs[None, :, :]) ** 2, axis=2))
    iu, ju = np.triu_indices(len(Xs), k=1)
    same_d = ys["dfa"][sl][iu] == ys["dfa"][sl][ju]
    same_p = ys["prefix"][sl][iu] == ys["prefix"][sl][ju]
    row["rms_dfa_within"] = float(D[iu[same_d & (~same_p)], ju[same_d & (~same_p)]].mean())
    row["rms_dfa_between"] = float(D[iu[~same_d], ju[~same_d]].mean())
    row["rms_dfa_margin"] = row["rms_dfa_between"] - row["rms_dfa_within"]
    row["rms_prefix_within"] = float(D[iu[same_p], ju[same_p]].mean())

    # Linear decoding (3-fold LDA, chance-corrected)
    for tk in ("dfa", "prefix", "k0", "k1", "k2"):
        row[f"lda_{tk}"] = cv_cc_lda(X1, ys[tk])

    # Spectral radius of Whh
    row["rho_whh"] = float(np.max(np.abs(np.linalg.eigvals(Whh1))))
    return row


def main() -> None:
    lab, *_ = build_stream_with_word_meta(WORDS, N_PROBE, BURN, seed=42)
    rows = []
    for ef in E_FRACS:
        tag = f"e{int(round(ef * 100)):02d}"
        for s in SEEDS:
            p = EXP_DIR / tag / f"model_seed{s}.npz"
            if p.exists():
                rows.append(eval_checkpoint(p, ef, s, lab))

    relu_rows = []
    if RELU_DIR.exists():
        for s in (1, 2, 3):
            p = RELU_DIR / f"model_seed{s}.npz"
            if p.exists():
                relu_rows.append(eval_checkpoint(p, None, s, lab))

    # DFA-only oracles for reference
    L = len(lab["char"]) - 1
    dfa_raw = [str(x) for x in lab["dfa"][BURN:L]]
    pref_raw = [str(x) for x in lab["prefix"][BURN:L]]
    oracles = {
        "prefix": float(empirical_oracle_cc(dfa_raw, pref_raw)),
    }

    OUT_JSON.write_text(json.dumps({"dale": rows, "relu": relu_rows, "oracles": oracles}, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} ({len(rows)} Dale runs, {len(relu_rows)} ReLU runs)")

    # Print summary table
    hdr = (f"{'E%':>4} {'Solv':>5} {'Iter':>6} {'Err':>6} {'dSI_dfa':>8} {'SI_E':>6} {'SI_I':>6} "
           f"{'HI80%':>6} {'Zero%':>6} {'Dead%':>6} {'d90':>5} {'PR':>5} {'Marg':>6} {'LDA_d':>6} {'LDA_p':>6}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for ef in E_FRACS:
        sub = [r for r in rows if abs(r["e_frac"] - ef) < 1e-6]
        n_sol = sum(r["solved"] for r in sub)
        sol = [r for r in sub if r["solved"]] or sub
        print(
            f"{int(round(ef*100)):>3}% {n_sol:>2}/{len(sub):<2} "
            f"{np.mean([r['stop_iter'] for r in sol]):>6.0f} "
            f"{np.mean([r['final_word_err'] for r in sub]):>6.3f} "
            f"{np.mean([r['dsi_dfa'] for r in sol]):>+8.3f} "
            f"{np.mean([r['si_dfa_e_1'] for r in sol]):>6.3f} "
            f"{np.mean([r['si_dfa_i_1'] for r in sol]):>6.3f} "
            f"{np.mean([r['hi80_dfa_1'] for r in sol]):>5.1f}% "
            f"{np.mean([r['zero_frac_1'] for r in sol])*100:>5.1f}% "
            f"{np.mean([r['dead_frac_1'] for r in sol])*100:>5.1f}% "
            f"{np.mean([r['d90'] for r in sol]):>5.1f} "
            f"{np.mean([r['pr'] for r in sol]):>5.1f} "
            f"{np.mean([r['rms_dfa_margin'] for r in sol]):>6.3f} "
            f"{np.mean([r['lda_dfa'] for r in sol]):>6.3f} "
            f"{np.mean([r['lda_prefix'] for r in sol]):>6.3f}"
        )
    if relu_rows:
        r = relu_rows
        print("-" * len(hdr))
        print(
            f"{'ReLU':>4} {sum(x['solved'] for x in r):>2}/{len(r):<2} "
            f"{np.mean([x['stop_iter'] for x in r]):>6.0f} "
            f"{np.mean([x['final_word_err'] for x in r]):>6.3f} "
            f"{np.mean([x['dsi_dfa'] for x in r]):>+8.3f} "
            f"{np.mean([x['si_dfa_1'] for x in r]):>6.3f} {'  n/a':>6} "
            f"{np.mean([x['hi80_dfa_1'] for x in r]):>5.1f}% "
            f"{np.mean([x['zero_frac_1'] for x in r])*100:>5.1f}% "
            f"{np.mean([x['dead_frac_1'] for x in r])*100:>5.1f}% "
            f"{np.mean([x['d90'] for x in r]):>5.1f} "
            f"{np.mean([x['pr'] for x in r]):>5.1f} "
            f"{np.mean([x['rms_dfa_margin'] for x in r]):>6.3f} "
            f"{np.mean([x['lda_dfa'] for x in r]):>6.3f} "
            f"{np.mean([x['lda_prefix'] for x in r]):>6.3f}"
        )

    # ---- Plot 2x3 summary figure ----
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 3, figsize=(13.2, 7.6), facecolor="white", layout="constrained")
    xs = np.array([int(round(ef * 100)) for ef in E_FRACS])

    def agg(key: str, solved_only: bool = True):
        means, sems = [], []
        for ef in E_FRACS:
            sub = [r for r in rows if abs(r["e_frac"] - ef) < 1e-6]
            if solved_only:
                sub = [r for r in sub if r["solved"]]
            vals = np.array([r[key] for r in sub], dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                means.append(np.nan); sems.append(np.nan)
            else:
                means.append(float(np.mean(vals)))
                sems.append(float(np.std(vals) / np.sqrt(len(vals))))
        return np.array(means), np.array(sems)

    # A: Learning speed & solved rate
    ax = axs[0, 0]
    m_it, s_it = agg("stop_iter", solved_only=True)
    sol_pct = [100.0 * np.mean([r["solved"] for r in rows if abs(r["e_frac"] - ef) < 1e-6]) for ef in E_FRACS]
    ax.errorbar(xs, m_it, s_it, fmt="-o", color="#111111", lw=2.0, ms=5.5, capsize=3, label="steps to solve")
    if relu_rows:
        ax.axhline(np.mean([r["stop_iter"] for r in relu_rows]), color="#4E79A7", ls="--", lw=1.4, label="unconstr. ReLU")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("steps to ≤3% word err")
    ax.set_xticks(xs); ax.grid(True, alpha=0.22)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xs, sol_pct, width=5.5, color="#2B8CBE", alpha=0.18, zorder=0)
    ax2.set_ylabel("solved (%)", color="#2B8CBE"); ax2.set_ylim(0, 115); ax2.tick_params(axis="y", colors="#2B8CBE")
    ax.set_title("A. Learning speed & solved rate", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)

    # B: Single-unit DFA Selectivity Index (trained E vs I vs all, plus init)
    ax = axs[0, 1]
    for key, lbl, col, fmt in [
        ("si_dfa_e_1", "E units (trained)", "#D62728", "-o"),
        ("si_dfa_i_1", "I units (trained)", "#2B8CBE", "-s"),
        ("si_dfa_1",   "all (trained)",     "#111111", "-^"),
        ("si_dfa_0",   "all (init)",        "#888888", ":o"),
    ]:
        m, s = agg(key)
        ax.errorbar(xs, m, s, fmt=fmt, color=col, lw=1.8, ms=4.8, capsize=2.5, label=lbl)
    if relu_rows:
        ax.axhline(np.mean([r["si_dfa_1"] for r in relu_rows]), color="#4E79A7", ls="--", lw=1.3, label="ReLU trained")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("mean DFA-state SI")
    ax.set_xticks(xs); ax.set_ylim(0.25, 0.92); ax.grid(True, alpha=0.22)
    ax.set_title("B. Single-unit DFA selectivity (SI)", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=8.0, ncol=2)

    # C: High-selectivity units (SI > 0.8) & ΔSI
    ax = axs[0, 2]
    for key, lbl, col, fmt in [
        ("hi80_dfa_e_1", "E units",   "#D62728", "-o"),
        ("hi80_dfa_i_1", "I units",   "#2B8CBE", "-s"),
        ("hi80_dfa_1",   "all units", "#111111", "-^"),
    ]:
        m, s = agg(key)
        ax.errorbar(xs, m / 100.0, s / 100.0, fmt=fmt, color=col, lw=1.8, ms=4.8, capsize=2.5, label=lbl)
    if relu_rows:
        ax.axhline(np.mean([r["hi80_dfa_1"] for r in relu_rows]) / 100.0, color="#666666", ls="--", lw=1.3, label="ReLU")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("fraction of units with SI > 0.8")
    ax.set_xticks(xs); ax.set_ylim(-0.02, 0.92); ax.grid(True, alpha=0.22)
    ax.set_title("C. High-selectivity fraction (SI > 0.8)", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=8.2)

    # D: Activity sparsity & dead units
    ax = axs[1, 0]
    for key, lbl, col, fmt in [
        ("zero_frac_e_1", "E silent frac",  "#D62728", "-o"),
        ("zero_frac_i_1", "I silent frac",  "#2B8CBE", "-s"),
        ("zero_frac_1",   "all silent frac","#111111", "-^"),
        ("dead_frac_1",   "dead units",     "#9467bd", "--d"),
    ]:
        m, s = agg(key)
        ax.errorbar(xs, m * 100.0, s * 100.0, fmt=fmt, color=col, lw=1.8, ms=4.8, capsize=2.5, label=lbl)
    if relu_rows:
        ax.axhline(np.mean([r["zero_frac_1"] for r in relu_rows]) * 100.0, color="#4E79A7", ls=":", lw=1.3, label="ReLU silent")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("fraction (%)")
    ax.set_xticks(xs); ax.set_ylim(-2, 95); ax.grid(True, alpha=0.22)
    ax.set_title("D. ReLU sparsity & dead units", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=8.0, ncol=2)

    # E: Intrinsic dimensionality (d90, PR) & DFA RMS margin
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
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", loc="center right", fontsize=7.8)

    # F: Linear decoding (LDA) vs E%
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
    ax.axhline(oracles["prefix"], color="#7B3294", ls=":", lw=1.4, label="prefix DFA oracle")
    ax.set_xlabel("% Excitatory (E)"); ax.set_ylabel("linear decoding (chance-corr.)")
    ax.set_xticks(xs); ax.set_ylim(0.25, 1.06); ax.grid(True, alpha=0.22)
    ax.set_title("F. Linear decoding (3-fold LDA)", fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=7.8, ncol=2)

    fig.suptitle("7-word lexicon: Dale's-law E/I ratio sweep (H = 50, 5 seeds per ratio, solved runs)",
                 fontsize=11.8, fontweight="bold")
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")
    print("\nE vs I breakdown (solved runs; or all runs if 0 solved):")
    print("E%    SI_E0->1      SI_I0->1      HI80_E  HI80_I  ZeroE   ZeroI   RateE  RateI  Rho")
    for ef in E_FRACS:
        sub_all = [r for r in rows if abs(r["e_frac"] - ef) < 1e-6]
        sub = [r for r in sub_all if r["solved"]] or sub_all
        m = lambda k: float(np.nanmean([r[k] for r in sub])) if any(np.isfinite(r[k]) for r in sub) else float("nan")
        print(
            f"{int(round(ef*100)):3d}%  {m('si_dfa_e_0'):.3f}->{m('si_dfa_e_1'):.3f}  "
            f"{m('si_dfa_i_0'):.3f}->{m('si_dfa_i_1'):.3f}  "
            f"{m('hi80_dfa_e_1'):5.1f}%  {m('hi80_dfa_i_1'):5.1f}%  "
            f"{m('zero_frac_e_1')*100:5.1f}%  {m('zero_frac_i_1')*100:5.1f}%  "
            f"{m('mean_rate_e_1'):5.2f}  {m('mean_rate_i_1'):5.2f}  {m('rho_whh'):4.2f}"
        )


if __name__ == "__main__":
    main()
