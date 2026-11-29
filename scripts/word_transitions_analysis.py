"""Experiment: Next-character RNN on a 16-word overlapping vocabulary with
controllable word-to-word Markov transition probabilities:
    P(w_{t+1} = succ(w_t) | w_t) = p + (1 - p) / N
    P(w_{t+1} = other     | w_t) = (1 - p) / N

Tests whether word-identity representations emerge under pure next-character
prediction when word identity becomes predictive of future tokens.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task import REGIMES
from visualize import (
    build_minimized_vocabulary_automaton,
    condense_hidden_states_by_prefix,
    run_forward_pass,
)


def linear_decode_corr(X: np.ndarray, y: np.ndarray, *, n_pcs: int | None = None) -> float:
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or int(np.min(counts)) < 2:
        return float("nan")
    Z = PCA(n_components=min(n_pcs, X.shape[0], X.shape[1])).fit_transform(X) if n_pcs else X
    n_splits = min(5, int(np.min(counts)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=1000, C=1.0)
    acc = float(np.mean(cross_val_score(clf, Z, y, cv=cv)))
    chance = 1.0 / len(classes)
    return (acc - chance) / (1.0 - chance)

WORDS = list(REGIMES["sixteen_word_four_letter"])
PS = (0.0, 0.4, 0.7, 0.9, 1.0)
PCA_PS = (0.0, 0.7, 1.0)
SEED = 42
HIDDEN_SIZE = 50
SEQ_LENGTH = 16
LR = 0.1
DROPOUT = 0.15
L2_LAMBDA = 1e-4
STEPS = 6000
N_WORDS_CORPUS = 15_000  # 60,000 chars
OUT_DIR = REPO_ROOT / "plots" / "word_transitions"

FEATURES = ("dfa", "char", "pos_begin", "pos_end", "word")
FEAT_COLORS = {
    "dfa": "#1f77b4",
    "char": "#e69f00",
    "pos_begin": "#009e73",
    "pos_end": "#cc79a7",
    "word": "#d55e00",
}
FEAT_LABELS = {
    "dfa": "i.i.d. DFA state",
    "char": "current char",
    "pos_begin": "pos from begin",
    "pos_end": "pos from end",
    "word": "word identity",
}


def build_successor_map(words: list[str], seed: int = 0) -> dict[str, str]:
    """Fixed derangement cycle over words so suffix families don't trivially align."""
    rng = np.random.RandomState(seed)
    perm = list(words)
    rng.shuffle(perm)
    return {perm[i]: perm[(i + 1) % len(perm)] for i in range(len(perm))}


def generate_markov_corpus(
    words: list[str],
    succ: dict[str, str],
    p: float,
    n_words: int,
    seed: int = SEED,
) -> tuple[str, list[str]]:
    rng = np.random.RandomState(seed)
    seq = [words[rng.randint(len(words))]]
    for _ in range(n_words - 1):
        if rng.rand() < p:
            seq.append(succ[seq[-1]])
        else:
            seq.append(words[rng.randint(len(words))])
    return "".join(seq), seq


def train_char_rnn(
    train_data: str,
    val_data: str,
    chars: list[str],
    *,
    seed: int = SEED,
    steps: int = STEPS,
) -> tuple[dict, float]:
    rng = np.random.RandomState(seed)
    char_to_ix = {ch: i for i, ch in enumerate(chars)}
    vocab_size = len(chars)

    Wxh = rng.randn(HIDDEN_SIZE, vocab_size) * 0.01
    Whh = rng.randn(HIDDEN_SIZE, HIDDEN_SIZE) * 0.01
    bh = np.zeros((HIDDEN_SIZE, 1))
    Why = rng.randn(vocab_size, HIDDEN_SIZE) * 0.01
    by = np.zeros((vocab_size, 1))

    params = [Wxh, Whh, bh, Why, by]
    mems = [np.zeros_like(x) for x in params]

    p_idx = 0
    hprev = np.zeros((HIDDEN_SIZE, 1))
    keep_prob = 1.0 - DROPOUT

    for step in range(steps):
        if p_idx + SEQ_LENGTH + 1 >= len(train_data) or step == 0:
            hprev = np.zeros((HIDDEN_SIZE, 1))
            p_idx = 0
        inputs = [char_to_ix[ch] for ch in train_data[p_idx : p_idx + SEQ_LENGTH]]
        targets = [char_to_ix[ch] for ch in train_data[p_idx + 1 : p_idx + SEQ_LENGTH + 1]]

        xs, hs, h_drop, masks, ps = {}, {}, {}, {}, {}
        hs[-1] = np.copy(hprev)
        for t in range(SEQ_LENGTH):
            x = np.zeros((vocab_size, 1))
            x[inputs[t]] = 1.0
            xs[t] = x
            hs[t] = np.tanh(Wxh @ x + Whh @ hs[t - 1] + bh)
            m = (rng.rand(HIDDEN_SIZE, 1) < keep_prob).astype(np.float64) / keep_prob
            masks[t] = m
            h_drop[t] = hs[t] * m
            y = Why @ h_drop[t] + by
            y -= np.max(y)
            e = np.exp(y)
            ps[t] = e / np.sum(e)

        dWxh = np.zeros_like(Wxh)
        dWhh = np.zeros_like(Whh)
        dbh = np.zeros_like(bh)
        dWhy = np.zeros_like(Why)
        dby = np.zeros_like(by)
        dhnext = np.zeros_like(hs[0])

        for t in reversed(range(SEQ_LENGTH)):
            dy = np.copy(ps[t])
            dy[targets[t]] -= 1.0
            dWhy += dy @ h_drop[t].T
            dby += dy
            dh = (Why.T @ dy) * masks[t] + dhnext
            dhraw = (1.0 - hs[t] * hs[t]) * dh
            dbh += dhraw
            dWxh += dhraw @ xs[t].T
            dWhh += dhraw @ hs[t - 1].T
            dhnext = Whh.T @ dhraw

        dWxh += L2_LAMBDA * Wxh
        dWhh += L2_LAMBDA * Whh
        dWhy += L2_LAMBDA * Why

        for param, dparam, mem in zip(params, [dWxh, dWhh, dbh, dWhy, dby], mems):
            np.clip(dparam, -5.0, 5.0, out=dparam)
            mem += dparam * dparam
            param += -LR * dparam / np.sqrt(mem + 1e-8)

        hprev = hs[SEQ_LENGTH - 1]
        p_idx += SEQ_LENGTH

    # Compute validation cross-entropy (nats/char)
    h = np.zeros((HIDDEN_SIZE, 1))
    ce_sum = 0.0
    n_eval = len(val_data) - 1
    for t in range(n_eval):
        x = np.zeros((vocab_size, 1))
        x[char_to_ix[val_data[t]]] = 1.0
        h = np.tanh(Wxh @ x + Whh @ h + bh)
        y = Why @ h + by
        y -= np.max(y)
        e = np.exp(y)
        prob = e / np.sum(e)
        ce_sum += -float(np.log(prob[char_to_ix[val_data[t + 1]], 0] + 1e-12))
    val_ce = ce_sum / n_eval

    model = {
        "Wxh": Wxh,
        "Whh": Whh,
        "Why": Why,
        "bh": bh,
        "by": by,
        "weights_input_to_hidden": Wxh,
        "weights_hidden_to_hidden": Whh,
        "weights_hidden_to_output": Why,
        "bias_hidden": bh,
        "bias_output": by,
        "chars": chars,
        "char_to_ix": char_to_ix,
        "ix_to_char": {i: ch for i, ch in enumerate(chars)},
        "hidden_size": HIDDEN_SIZE,
        "vocab_size": vocab_size,
        "objective": "char",
    }
    return model, val_ce


def extract_prefix_labels(condensed, automaton, words: list[str]) -> dict[str, np.ndarray]:
    prefix_to_state = {
        pref: st for st, prefs in automaton.state_prefixes.items() for pref in prefs
    }
    dfa_ids, char_ids, pos_b, pos_e, word_ids = [], [], [], [], []
    char_map: dict[str, int] = {}
    word_map = {w: i for i, w in enumerate(words)}
    for lbl in condensed.labels:
        pref = lbl.split(" ")[-1] if " " in lbl else lbl
        matching = [w for w in words if w.startswith(pref)]
        w = matching[0] if matching else words[0]
        dfa_ids.append(prefix_to_state.get(pref, 0))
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
    succ = build_successor_map(WORDS, seed=7)
    chars = sorted(set("".join(WORDS)))
    automaton = build_minimized_vocabulary_automaton(WORDS)

    results = {}
    pca_snaps = {}

    for p in PS:
        print(f"Training p={p:.2f}...", flush=True)
        corpus, _ = generate_markov_corpus(WORDS, succ, p, N_WORDS_CORPUS, seed=SEED)
        split = int(len(corpus) * 0.9)
        train_data, val_data = corpus[:split], corpus[split:]
        model, val_ce = train_char_rnn(train_data, val_data, chars, seed=SEED, steps=STEPS)

        # Evaluate hidden states on a fresh stream from the SAME Markov distribution
        eval_text, eval_words = generate_markov_corpus(WORDS, succ, p, 400, seed=999)
        states, probs = run_forward_pass(model, eval_text, "rnn")

        # 1) Condensed prefix analysis (Fig 8 / Fig 10 style)
        condensed = condense_hidden_states_by_prefix(
            eval_text, states, probs, spaced=False, words=WORDS
        )
        H = condensed.hidden_states
        feat_y = extract_prefix_labels(condensed, automaton, WORDS)

        pca = PCA(n_components=min(10, H.shape[0], H.shape[1]))
        Z = pca.fit_transform(H)
        ev2 = float(np.sum(pca.explained_variance_ratio_[:2]))

        sep, dec_pc5, dec_full = {}, {}, {}
        for feat in FEATURES:
            y = feat_y[feat]
            sep[feat] = l2_separation_score(H, y)
            dec_full[feat] = linear_decode_corr(H, y, n_pcs=None)
            dec_pc5[feat] = linear_decode_corr(H, y, n_pcs=5)

        # 2) Token-level word-identity decoding by in-word position (pos 0, 1, 2, 3)
        word_map = {w: i for i, w in enumerate(WORDS)}
        tok_word = np.repeat([word_map[w] for w in eval_words], 4)
        tok_pos = np.tile(np.arange(4), len(eval_words))
        H_tok = states[20:]
        w_tok = tok_word[20:]
        pos_tok = tok_pos[20:]
        word_dec_by_pos = {}
        for pos in range(4):
            mask = pos_tok == pos
            word_dec_by_pos[str(pos)] = linear_decode_corr(H_tok[mask], w_tok[mask], n_pcs=None)

        results[p] = {
            "val_ce": val_ce,
            "ev2": ev2,
            "sep": sep,
            "dec_pc5": dec_pc5,
            "dec_full": dec_full,
            "word_dec_by_pos": word_dec_by_pos,
        }
        print(
            f"  p={p:.2f} | val_ce={val_ce:.3f} | ev2={ev2:.2f} | "
            f"sep(dfa={sep['dfa']:.2f}, word={sep['word']:.2f}) | "
            f"word_by_pos={[round(word_dec_by_pos[str(i)], 2) for i in range(4)]}",
            flush=True,
        )
        if p in PCA_PS:
            pca_snaps[p] = (Z[:, :2], pca.explained_variance_ratio_[:2], feat_y)

    (OUT_DIR / "word_transitions_metrics.json").write_text(
        json.dumps({str(k): v for k, v in results.items()}, indent=2), encoding="utf-8"
    )

    # Build summary figure
    fig = plt.figure(figsize=(20, 12.5), dpi=180)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.15], hspace=0.38, wspace=0.28)
    fig.suptitle(
        "Word-to-word transitions under pure next-char prediction (16-word overlapping vocab, seed 42)",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )

    # Row 0 & 1: PCA scatter for p = 0.0, 0.7, 1.0 (colored by DFA state vs word identity)
    for col, p in enumerate(PCA_PS):
        Z2, evr, fy = pca_snaps[p]
        for row, (fkey, rlabel) in enumerate([("dfa", "i.i.d. DFA state"), ("word", "word identity")]):
            ax = fig.add_subplot(gs[row, col])
            ax.scatter(
                Z2[:, 0], Z2[:, 1],
                c=fy[fkey], cmap="tab20", s=50, edgecolors="k", linewidths=0.45,
            )
            if row == 0:
                ce = results[p]["val_ce"]
                ax.set_title(f"p = {p:.1f}  (val CE = {ce:.2f} nats/char)", fontsize=12, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{rlabel}\nPC2 ({evr[1]*100:.1f}%)", fontsize=10, fontweight="bold")
            else:
                ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)", fontsize=8.5)
            ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)", fontsize=8.5)
            ax.grid(alpha=0.25)

    # Row 2: 3 quantitative plots
    ps_arr = np.array(PS)

    ax1 = fig.add_subplot(gs[2, 0])
    for feat in FEATURES:
        ys = [results[p]["sep"][feat] for p in PS]
        ax1.plot(ps_arr, ys, "-o", color=FEAT_COLORS[feat], label=FEAT_LABELS[feat], lw=2.2, ms=5)
    ax1.axhline(0, color="gray", ls="--", lw=1, alpha=0.6)
    ax1.set_title("L2 clustering separation (1 − within/between)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("transition predictability p (0 = uniform, 1 = deterministic)")
    ax1.set_ylabel("separation score")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", fontsize=8.5, framealpha=0.9)

    ax2 = fig.add_subplot(gs[2, 1])
    for feat in FEATURES:
        ys = [results[p]["dec_pc5"][feat] for p in PS]
        ax2.plot(ps_arr, ys, "-o", color=FEAT_COLORS[feat], label=FEAT_LABELS[feat], lw=2.2, ms=5)
    ev2s = [results[p]["ev2"] for p in PS]
    ax2.plot(ps_arr, ev2s, "--s", color="black", label="PC1+PC2 var", lw=1.8, ms=4.5, alpha=0.8)
    ax2.set_title("Top-5 PC decoding & PC1+PC2 variance", fontsize=11, fontweight="bold")
    ax2.set_xlabel("transition predictability p")
    ax2.set_ylabel("normalized acc / variance")
    ax2.set_ylim(-0.05, 1.08)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=8, ncol=2, framealpha=0.9)

    ax3 = fig.add_subplot(gs[2, 2])
    pos_colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    for pos in range(4):
        ys = [results[p]["word_dec_by_pos"][str(pos)] for p in PS]
        ax3.plot(ps_arr, ys, "-o", color=pos_colors[pos], label=f"letter pos {pos+1}/4", lw=2.2, ms=5)
    ax3.set_title("Word-identity decoding by in-word position", fontsize=11, fontweight="bold")
    ax3.set_xlabel("transition predictability p")
    ax3.set_ylabel("chance-corrected accuracy (full H)")
    ax3.set_ylim(-0.05, 1.08)
    ax3.grid(alpha=0.25)
    ax3.legend(loc="lower right", fontsize=9, framealpha=0.9)

    save_path = OUT_DIR / "word_transitions_summary.png"
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {save_path}")


if __name__ == "__main__":
    main()
