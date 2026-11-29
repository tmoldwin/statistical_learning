"""Sweep the tradeoff alpha in L = (1 - alpha) * L_char + alpha * L_word
using a shared-hidden-state vanilla tanh RNN with dual linear heads
(next-character + word-identity) on the poster demo vocab
(eight_word_ate_at_demo_ns).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment import input_path
from vocab_diagrams import word_index_array
from visualize import (
    build_minimized_vocabulary_automaton,
    build_vocabulary_coverage_text,
    condense_hidden_states_by_prefix,
    run_forward_pass,
    vocabulary_for_experiment,
)
from viz.single_task_decoding import (
    WORD_DECODING_FEATURES,
    chance_corrected,
    decode_feature_curve,
)

TASK = "eight_word_ate_at_demo_ns"
ALPHAS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
PCA_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEED = 42
HIDDEN_SIZE = 50
SEQ_LENGTH = 16
LR = 0.1
DROPOUT = 0.15
L2_LAMBDA = 1e-4
STEPS = 2000
OUT_DIR = REPO_ROOT / "plots" / "objective_tradeoff"

FEATURES = ("dfa", "char", "pos_begin", "pos_end", "word")
FEAT_COLORS = {
    "dfa": "#1f77b4",
    "char": "#e69f00",
    "pos_begin": "#009e73",
    "pos_end": "#cc79a7",
    "word": "#d55e00",
}
FEAT_LABELS = {
    "dfa": "DFA state",
    "char": "current char",
    "pos_begin": "pos from begin",
    "pos_end": "pos from end",
    "word": "word identity",
}


def train_dual_rnn(
    train_data: str,
    chars: list[str],
    words: list[str],
    alpha: float,
    *,
    seed: int = SEED,
    steps: int = STEPS,
) -> dict:
    rng = np.random.RandomState(seed)
    char_to_ix = {ch: i for i, ch in enumerate(chars)}
    vocab_size = len(chars)
    n_words = len(words)
    word_targets = word_index_array(train_data, sorted(words), spaced=False)

    Wxh = rng.randn(HIDDEN_SIZE, vocab_size) * 0.01
    Whh = rng.randn(HIDDEN_SIZE, HIDDEN_SIZE) * 0.01
    bh = np.zeros((HIDDEN_SIZE, 1))
    Why_c = rng.randn(vocab_size, HIDDEN_SIZE) * 0.01
    by_c = np.zeros((vocab_size, 1))
    Why_w = rng.randn(n_words, HIDDEN_SIZE) * 0.01
    by_w = np.zeros((n_words, 1))

    params = [Wxh, Whh, bh, Why_c, by_c, Why_w, by_w]
    mems = [np.zeros_like(p) for p in params]

    p = 0
    hprev = np.zeros((HIDDEN_SIZE, 1))
    keep_prob = 1.0 - DROPOUT

    for step in range(steps):
        if p + SEQ_LENGTH + 1 >= len(train_data) or step == 0:
            hprev = np.zeros((HIDDEN_SIZE, 1))
            p = 0
        inputs = [char_to_ix[ch] for ch in train_data[p : p + SEQ_LENGTH]]
        t_char = [char_to_ix[ch] for ch in train_data[p + 1 : p + SEQ_LENGTH + 1]]
        t_word = word_targets[p : p + SEQ_LENGTH]

        xs, hs, h_drop, masks, ps_c, ps_w = {}, {}, {}, {}, {}, {}
        hs[-1] = np.copy(hprev)
        for t in range(SEQ_LENGTH):
            x = np.zeros((vocab_size, 1))
            x[inputs[t]] = 1.0
            xs[t] = x
            hs[t] = np.tanh(Wxh @ x + Whh @ hs[t - 1] + bh)
            m = (rng.rand(HIDDEN_SIZE, 1) < keep_prob).astype(np.float64) / keep_prob
            masks[t] = m
            h_drop[t] = hs[t] * m

            if alpha < 1.0:
                yc = Why_c @ h_drop[t] + by_c
                yc -= np.max(yc)
                ec = np.exp(yc)
                ps_c[t] = ec / np.sum(ec)
            if alpha > 0.0:
                yw = Why_w @ h_drop[t] + by_w
                yw -= np.max(yw)
                ew = np.exp(yw)
                ps_w[t] = ew / np.sum(ew)

        dWxh = np.zeros_like(Wxh)
        dWhh = np.zeros_like(Whh)
        dbh = np.zeros_like(bh)
        dWhy_c = np.zeros_like(Why_c)
        dby_c = np.zeros_like(by_c)
        dWhy_w = np.zeros_like(Why_w)
        dby_w = np.zeros_like(by_w)
        dhnext = np.zeros_like(hs[0])

        for t in reversed(range(SEQ_LENGTH)):
            dh_drop = np.zeros_like(hs[0])
            if alpha < 1.0:
                dy_c = np.copy(ps_c[t])
                dy_c[t_char[t]] -= 1.0
                dy_c *= 1.0 - alpha
                dWhy_c += dy_c @ h_drop[t].T
                dby_c += dy_c
                dh_drop += Why_c.T @ dy_c
            if alpha > 0.0 and t_word[t] >= 0:
                dy_w = np.copy(ps_w[t])
                dy_w[t_word[t]] -= 1.0
                dy_w *= alpha
                dWhy_w += dy_w @ h_drop[t].T
                dby_w += dy_w
                dh_drop += Why_w.T @ dy_w

            dh = dh_drop * masks[t] + dhnext
            dhraw = (1.0 - hs[t] * hs[t]) * dh
            dbh += dhraw
            dWxh += dhraw @ xs[t].T
            dWhh += dhraw @ hs[t - 1].T
            dhnext = Whh.T @ dhraw

        # L2 regularization on weight matrices
        dWxh += L2_LAMBDA * Wxh
        dWhh += L2_LAMBDA * Whh
        if alpha < 1.0:
            dWhy_c += L2_LAMBDA * Why_c
        if alpha > 0.0:
            dWhy_w += L2_LAMBDA * Why_w

        grads = [dWxh, dWhh, dbh, dWhy_c, dby_c, dWhy_w, dby_w]
        for param, dparam, mem in zip(params, grads, mems):
            np.clip(dparam, -5.0, 5.0, out=dparam)
            mem += dparam * dparam
            param += -LR * dparam / np.sqrt(mem + 1e-8)

        hprev = hs[SEQ_LENGTH - 1]
        p += SEQ_LENGTH

    return {
        "Wxh": Wxh,
        "Whh": Whh,
        "Why": Why_c,
        "bh": bh,
        "by": by_c,
        "weights_input_to_hidden": Wxh,
        "weights_hidden_to_hidden": Whh,
        "weights_hidden_to_output": Why_c,
        "bias_hidden": bh,
        "bias_output": by_c,
        "Why_word": Why_w,
        "by_word": by_w,
        "chars": chars,
        "char_to_ix": char_to_ix,
        "ix_to_char": {i: ch for i, ch in enumerate(chars)},
        "hidden_size": HIDDEN_SIZE,
        "vocab_size": vocab_size,
        "objective": "char",
    }


def extract_prefix_labels(condensed, automaton, words: list[str]) -> dict[str, np.ndarray]:
    """Compute feature labels for each condensed prefix."""
    labels = condensed.labels
    prefix_to_state = {
        pref: st for st, prefs in automaton.state_prefixes.items() for pref in prefs
    }
    dfa_ids, char_ids, pos_b, pos_e, word_ids = [], [], [], [], []
    char_map: dict[str, int] = {}
    word_map = {w: i for i, w in enumerate(words)}
    for lbl in labels:
        pref = lbl.split(" ")[-1] if " " in lbl else lbl
        matching = [w for w in words if w.startswith(pref)]
        w = matching[0] if matching else words[0]
        state = prefix_to_state.get(pref, prefix_to_state.get("", 0))
        dfa_ids.append(state)
        ch = pref[-1]
        if ch not in char_map:
            char_map[ch] = len(char_map)
        char_ids.append(char_map[ch])
        pos_b.append(len(pref) - 1)
        pos_e.append(len(w) - len(pref))
        word_ids.append(word_map[w])
    return {
        "dfa": np.array(dfa_ids),
        "char": np.array(char_ids),
        "pos_begin": np.array(pos_b),
        "pos_end": np.array(pos_e),
        "word": np.array(word_ids),
    }


def l2_separation_score(H: np.ndarray, y: np.ndarray) -> float:
    """Return 1 - mean(within-class L2) / mean(between-class L2)."""
    n = len(y)
    within, between = [], []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(H[i] - H[j]))
            if y[i] == y[j]:
                within.append(d)
            else:
                between.append(d)
    if not within or not between:
        return float("nan")
    return 1.0 - (float(np.mean(within)) / float(np.mean(between)))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus = input_path(TASK).read_text(encoding="utf-8")
    train_data = corpus[: int(len(corpus) * 0.9)]
    chars = sorted(set(corpus))
    words = vocabulary_for_experiment(TASK)
    automaton = build_minimized_vocabulary_automaton(words)
    viz_text = build_vocabulary_coverage_text(words, spaced=False)

    results = {}
    pca_snapshots = {}

    for alpha in ALPHAS:
        print(f"Training alpha={alpha:.2f}...", flush=True)
        model = train_dual_rnn(train_data, chars, words, alpha)
        states, probs = run_forward_pass(model, viz_text, "rnn")
        condensed = condense_hidden_states_by_prefix(
            viz_text, states, probs, spaced=False, words=words
        )
        H = condensed.hidden_states
        feat_y = extract_prefix_labels(condensed, automaton, words)

        pca = PCA(n_components=min(10, H.shape[0], H.shape[1]))
        Z = pca.fit_transform(H)
        ev2 = float(np.sum(pca.explained_variance_ratio_[:2]))

        sep = {}
        dec_pc5 = {}
        dec_full = {}
        for feat in FEATURES:
            y = feat_y[feat]
            sep[feat] = l2_separation_score(H, y)
            curve = decode_feature_curve(H, y, max_k=5, basis="pca")
            if curve is not None:
                ch = float(curve["chance"])
                dec_full[feat] = float(chance_corrected(float(curve["full_hidden"]), ch))
                by_k = curve.get("by_k") or {}
                k5 = by_k.get(5, by_k.get("5", float("nan")))
                dec_pc5[feat] = float(chance_corrected(float(k5), ch))
            else:
                dec_full[feat] = float("nan")
                dec_pc5[feat] = float("nan")

        results[alpha] = {
            "ev2": ev2,
            "sep": sep,
            "dec_pc5": dec_pc5,
            "dec_full": dec_full,
        }
        if alpha in PCA_ALPHAS:
            pca_snapshots[alpha] = (Z[:, :2], pca.explained_variance_ratio_[:2], feat_y)

    # Save JSON metrics
    (OUT_DIR / "tradeoff_metrics.json").write_text(
        json.dumps({str(k): v for k, v in results.items()}, indent=2), encoding="utf-8"
    )

    # Plot summary figure
    fig = plt.figure(figsize=(20, 11.5), dpi=180)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 1.15], hspace=0.38, wspace=0.28)

    fig.suptitle(
        "Dual-objective tradeoff: L = (1 − α) L_next-char + α L_word  (8-word poster vocab, seed 42)",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )

    # Rows 0 & 1: PCA scatter colored by DFA state and word identity
    for col, alpha in enumerate(PCA_ALPHAS):
        Z2, evr, fy = pca_snapshots[alpha]
        for row, (fkey, rlabel) in enumerate([("dfa", "DFA state"), ("word", "word identity")]):
            ax = fig.add_subplot(gs[row, col])
            ax.scatter(
                Z2[:, 0], Z2[:, 1],
                c=fy[fkey], cmap="tab10", s=55, edgecolors="k", linewidths=0.5,
            )
            if row == 0:
                ax.set_title(f"α = {alpha:.2f}", fontsize=12, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{rlabel}\nPC2 ({evr[1]*100:.1f}%)", fontsize=10, fontweight="bold")
            else:
                ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)", fontsize=8.5)
            ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)", fontsize=8.5)
            ax.grid(alpha=0.25)

    # Row 2: 3 quantitative tradeoff curves spanning 5 columns
    alphas_arr = np.array(ALPHAS)
    sub_gs = gs[2, :].subgridspec(1, 3, wspace=0.26)

    ax1 = fig.add_subplot(sub_gs[0, 0])
    for feat in FEATURES:
        ys = [results[a]["sep"][feat] for a in ALPHAS]
        ax1.plot(alphas_arr, ys, "-o", color=FEAT_COLORS[feat], label=FEAT_LABELS[feat], lw=2.2, ms=5)
    ax1.axhline(0, color="gray", ls="--", lw=1, alpha=0.6)
    ax1.set_title("L2 clustering separation (1 − within/between)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("α (0 = next-char, 1 = word-id)")
    ax1.set_ylabel("separation score")
    ax1.grid(alpha=0.25)

    ax2 = fig.add_subplot(sub_gs[0, 1])
    for feat in FEATURES:
        ys = [results[a]["dec_pc5"][feat] for a in ALPHAS]
        ax2.plot(alphas_arr, ys, "-o", color=FEAT_COLORS[feat], label=FEAT_LABELS[feat], lw=2.2, ms=5)
    ax2.set_title("Top-5 PC linear decoding (chance-corrected)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("α (0 = next-char, 1 = word-id)")
    ax2.set_ylabel("normalized accuracy")
    ax2.set_ylim(-0.05, 1.08)
    ax2.grid(alpha=0.25)

    ax3 = fig.add_subplot(sub_gs[0, 2])
    for feat in FEATURES:
        ys = [results[a]["dec_full"][feat] for a in ALPHAS]
        ax3.plot(alphas_arr, ys, "-o", color=FEAT_COLORS[feat], label=FEAT_LABELS[feat], lw=2.2, ms=5)
    ev2s = [results[a]["ev2"] for a in ALPHAS]
    ax3.plot(alphas_arr, ev2s, "--s", color="black", label="PC1+PC2 var", lw=1.8, ms=4.5, alpha=0.8)
    ax3.set_title("Full-hidden decoding & PC1+PC2 variance", fontsize=11, fontweight="bold")
    ax3.set_xlabel("α (0 = next-char, 1 = word-id)")
    ax3.set_ylabel("score / variance fraction")
    ax3.set_ylim(-0.05, 1.08)
    ax3.grid(alpha=0.25)
    ax3.legend(loc="lower left", fontsize=8.5, ncol=2, framealpha=0.9)

    save_path = OUT_DIR / "tradeoff_summary.png"
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {save_path}")


if __name__ == "__main__":
    main()
