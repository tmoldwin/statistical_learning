"""Compare an RNN trained on an i.i.d. 16-word stream vs a hardcoded
allowed/disallowed word-transition grammar (A -> B -> C -> D -> A,
orthogonal to the 4 suffix families -ake/-ank/-ate/-ant), using the
exact poster Fig 8 (PCA geometry + L2 within/between/shuffle bars)
and Fig 10 (top-k PCA & random-neuron linear decoding) layout.
"""

from __future__ import annotations

import subprocess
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

from experiment import TASKS, input_path, model_path
from task import REGIMES
from visualize import (
    build_minimized_vocabulary_automaton,
    condense_hidden_states_by_prefix,
    load_model_for_viz,
    run_forward_pass,
)

TASK = "sixteen_word_four_letter_ns"
WORDS = list(REGIMES["sixteen_word_four_letter"])
SEED = 42
OUT_DIR = REPO_ROOT / "plots" / "word_grammar"

# Hardcoded allowed word-to-word transitions: 4 classes (A -> B -> C -> D -> A),
# each containing 1 word from each suffix family (-ake, -ank, -ate, -ant).
# Every word has 4 ALLOWED successors and 12 DISALLOWED successors.
CLASSES = {
    "A": ["bake", "tank", "late", "cant"],
    "B": ["cake", "rank", "mate", "pant"],
    "C": ["lake", "sank", "rate", "rant"],
    "D": ["rake", "bank", "gate", "want"],
}
NEXT_CLASS = {"A": "B", "B": "C", "C": "D", "D": "A"}
ALLOWED_TRANSITIONS: dict[str, list[str]] = {
    w: list(CLASSES[NEXT_CLASS[cls]])
    for cls, ws in CLASSES.items()
    for w in ws
}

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
    "pos_begin": "pos begin",
    "pos_end": "pos end",
    "word": "word identity",
}


def generate_grammar_corpus(n_chars: int = 50_000, seed: int = SEED) -> str:
    rng = np.random.RandomState(seed)
    w = WORDS[rng.randint(len(WORDS))]
    out = [w]
    total = len(w)
    while total < n_chars:
        allowed = ALLOWED_TRANSITIONS[w]
        w = allowed[rng.randint(len(allowed))]
        out.append(w)
        total += len(w)
    return "".join(out)[:n_chars]


def check_legal_transition_rate(model_npz: Path, n_chars: int = 4000, seed: int = 0) -> float:
    model = load_model_for_viz(str(model_npz), "rnn")
    chars = list(model["chars"])
    char_to_ix = {c: i for i, c in enumerate(chars)}
    Wxh = model["weights_input_to_hidden"]
    Whh = model["weights_hidden_to_hidden"]
    Why = model["weights_hidden_to_output"]
    bh = model["bias_hidden"]
    by = model["bias_output"]

    rng = np.random.RandomState(seed)
    h = np.zeros((Wxh.shape[0], 1))
    seed_word = "bake"
    for ch in seed_word:
        x = np.zeros((len(chars), 1))
        x[char_to_ix[ch]] = 1.0
        h = np.tanh(Wxh @ x + Whh @ h + bh)

    gen = list(seed_word)
    for _ in range(n_chars):
        y = Why @ h + by
        y -= np.max(y)
        p = np.exp(y).ravel()
        p /= p.sum()
        ix = int(rng.choice(len(chars), p=p))
        gen.append(chars[ix])
        x = np.zeros((len(chars), 1))
        x[ix] = 1.0
        h = np.tanh(Wxh @ x + Whh @ h + bh)

    text = "".join(gen)
    parsed = [text[i : i + 4] for i in range(0, len(text) - 3, 4)]
    valid_pairs = 0
    legal_pairs = 0
    for a, b in zip(parsed[:-1], parsed[1:]):
        if a in ALLOWED_TRANSITIONS and b in ALLOWED_TRANSITIONS:
            valid_pairs += 1
            if b in ALLOWED_TRANSITIONS[a]:
                legal_pairs += 1
    return legal_pairs / valid_pairs if valid_pairs else 0.0


def extract_token_labels(text: str, automaton) -> dict[str, np.ndarray]:
    """Compute per-token feature labels for a 4-letter-word stream."""
    prefix_to_state = {
        pref: st for st, prefs in automaton.state_prefixes.items() for pref in prefs
    }
    char_map = {c: i for i, c in enumerate(sorted(set("".join(WORDS))))}
    word_map = {w: i for i, w in enumerate(WORDS)}

    n_words = len(text) // 4
    dfa_ids, char_ids, pos_b, pos_e, word_ids = [], [], [], [], []
    for wi in range(n_words):
        w = text[4 * wi : 4 * wi + 4]
        wid = word_map.get(w, 0)
        for pos in range(4):
            pref = w[: pos + 1]
            dfa_ids.append(prefix_to_state.get(pref, 0))
            char_ids.append(char_map[w[pos]])
            pos_b.append(pos)
            pos_e.append(3 - pos)
            word_ids.append(wid)
    return {
        "dfa": np.array(dfa_ids),
        "char": np.array(char_ids),
        "pos_begin": np.array(pos_b),
        "pos_end": np.array(pos_e),
        "word": np.array(word_ids),
    }


def extract_prefix_labels(condensed, automaton) -> dict[str, np.ndarray]:
    prefix_to_state = {
        pref: st for st, prefs in automaton.state_prefixes.items() for pref in prefs
    }
    char_map = {c: i for i, c in enumerate(sorted(set("".join(WORDS))))}
    word_map = {w: i for i, w in enumerate(WORDS)}
    dfa_ids, char_ids, pos_b, pos_e, word_ids = [], [], [], [], []
    for lbl in condensed.labels:
        pref = lbl.split(" ")[-1] if " " in lbl else lbl
        matching = [w for w in WORDS if w.startswith(pref)]
        w = matching[0] if matching else WORDS[0]
        dfa_ids.append(prefix_to_state.get(pref, 0))
        char_ids.append(char_map[pref[-1]])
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


def within_between_shuffle_l2(H: np.ndarray, y: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    n = len(y)
    # Pairwise L2 matrix
    diff = H[:, None, :] - H[None, :, :]
    D = np.linalg.norm(diff, axis=-1)
    iu, ju = np.triu_indices(n, k=1)
    same = y[iu] == y[ju]
    w_mean = float(np.mean(D[iu[same], ju[same]])) if np.any(same) else float("nan")
    b_mean = float(np.mean(D[iu[~same], ju[~same]])) if np.any(~same) else float("nan")
    rng = np.random.RandomState(seed)
    y_shuf = rng.permutation(y)
    same_s = y_shuf[iu] == y_shuf[ju]
    s_mean = float(np.mean(D[iu[same_s], ju[same_s]])) if np.any(same_s) else float("nan")
    return w_mean, b_mean, s_mean


def decode_curve(X: np.ndarray, y: np.ndarray, ks: list[int], mode: str = "pca") -> tuple[list[float], float]:
    classes, counts = np.unique(y, return_counts=True)
    chance = 1.0 / len(classes)
    cv = StratifiedKFold(n_splits=min(5, int(np.min(counts))), shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=500, C=1.0)

    def score(Z: np.ndarray) -> float:
        acc = float(np.mean(cross_val_score(clf, Z, y, cv=cv)))
        return (acc - chance) / (1.0 - chance)

    full = score(X)
    vals = []
    if mode == "pca":
        Z_all = PCA(n_components=min(max(ks), X.shape[1], X.shape[0])).fit_transform(X)
        for k in ks:
            vals.append(score(Z_all[:, :k]))
    else:
        rng = np.random.RandomState(0)
        for k in ks:
            draws = []
            for _ in range(5):
                idx = rng.choice(X.shape[1], size=k, replace=False)
                draws.append(score(X[:, idx]))
            vals.append(float(np.mean(draws)))
    return vals, full


def plot_fig8(H_pref: np.ndarray, fy_pref: dict[str, np.ndarray], title: str, save_path: Path) -> None:
    pca = PCA(n_components=2)
    Z = pca.fit_transform(H_pref)
    evr = pca.explained_variance_ratio_

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=160)
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    panel_order = [
        ("dfa", "PCA · DFA state", "tab20"),
        ("char", "current char", "tab20"),
        ("word", "word identity", "tab20"),
        ("pos_begin", "position from beginning", "YlGnBu"),
        ("pos_end", "position from end", "Reds"),
    ]
    for ax, (fkey, ptitle, cmap) in zip(axes.flat[:5], panel_order):
        ax.scatter(Z[:, 0], Z[:, 1], c=fy_pref[fkey], cmap=cmap, s=55, edgecolors="k", linewidths=0.45)
        ax.set_title(ptitle, fontsize=10.5, fontweight="bold", color=FEAT_COLORS[fkey])
        ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)", fontsize=8.5)
        ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)", fontsize=8.5)
        ax.grid(alpha=0.25)

    # Bottom-right: Pairwise within / between / shuffle L2 bar chart
    ax_bar = axes[1, 2]
    x = np.arange(len(FEATURES))
    w = 0.25
    for i, fkey in enumerate(FEATURES):
        wi, bi, si = within_between_shuffle_l2(H_pref, fy_pref[fkey])
        c = FEAT_COLORS[fkey]
        ax_bar.bar(i - w, wi, width=w, color=c, label="within" if i == 0 else None)
        ax_bar.bar(i, bi, width=w, color=c, alpha=0.45, hatch="///", edgecolor=c, label="between" if i == 0 else None)
        ax_bar.bar(i + w, si, width=w, color=c, alpha=0.22, edgecolor=c, label="shuffle" if i == 0 else None)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["DFA", "char", "pos begin", "pos end", "word"], rotation=30, ha="right", fontsize=8.5)
    ax_bar.set_ylabel("L2 distance (hidden state)", fontsize=9)
    ax_bar.set_title("Pairwise within / between / shuffle", fontsize=10, fontweight="bold")
    ax_bar.legend(fontsize=7.5, loc="upper left")
    ax_bar.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fig10(H_tok: np.ndarray, fy_tok: dict[str, np.ndarray], title: str, save_path: Path) -> None:
    ks = [1, 2, 3, 5, 8, 12, 16, 20]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)

    for ax, mode, subtitle in [
        (axes[0], "pca", "top-k PCA"),
        (axes[1], "neurons", "random neurons (5 draws)"),
    ]:
        for fkey in FEATURES:
            vals, full = decode_curve(H_tok, fy_tok[fkey], ks, mode=mode)
            c = FEAT_COLORS[fkey]
            ax.plot(ks, vals, "-o", color=c, lw=2.0, ms=4, label=FEAT_LABELS[fkey])
            ax.scatter([22.5], [full], marker="*", s=130, color=c, edgecolors="k", linewidths=0.5, zorder=5)
        ax.set_title(subtitle, fontsize=11, fontweight="bold")
        ax.set_xlabel("# PCs / neurons  |  ★ = full hidden", fontsize=9)
        ax.set_ylabel("(accuracy − chance) / (1 − chance)", fontsize=9)
        ax.set_ylim(-0.05, 1.08)
        ax.set_xticks([1, 5, 10, 15, 20, 22.5])
        ax.set_xticklabels(["1", "5", "10", "15", "20", "full"])
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.96), frameon=False, fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_condition(label: str, corpus_text: str, out_sub: Path) -> tuple[Path, Path, float]:
    out_sub.mkdir(parents=True, exist_ok=True)
    corpus_file = input_path(TASK)
    corpus_file.parent.mkdir(parents=True, exist_ok=True)
    corpus_file.write_text(corpus_text, encoding="utf-8")

    ckpt = model_path(TASK, "rnn")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    cfg = TASKS[TASK]
    cmd = [
        sys.executable,
        "rnn/min_char_rnn.py",
        "--input", str(corpus_file),
        "--model", str(ckpt),
        "--exp", TASK,
        "--seed", str(SEED),
        "--hidden-size", str(cfg["hidden_size"]),
        "--sequence-length", str(cfg["sequence_length"]),
        "--target-word-error", "0",
        "--steps", "20000",
    ]
    print(f"\n=== Training {label} ===", flush=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)

    legal_rate = check_legal_transition_rate(ckpt)
    print(f"[{label}] generated legal-transition rate: {legal_rate*100:.1f}% (chance = 25.0%)", flush=True)

    model = load_model_for_viz(str(ckpt), "rnn")
    automaton = build_minimized_vocabulary_automaton(WORDS)
    # Use held-out tail of the same distribution (2000 chars = 500 words)
    eval_text = corpus_text[-2000:]
    states, probs = run_forward_pass(model, eval_text, "rnn")
    condensed = condense_hidden_states_by_prefix(eval_text, states, probs, spaced=False, words=WORDS)

    fy_pref = extract_prefix_labels(condensed, automaton)
    fy_tok = extract_token_labels(eval_text, automaton)
    # Drop 20-char warmup for token decoding
    H_tok = states[20:]
    fy_tok = {k: v[20:] for k, v in fy_tok.items()}

    fig8_path = out_sub / "fig8.png"
    fig10_path = out_sub / "fig10.png"
    plot_fig8(condensed.hidden_states, fy_pref, f"{label} — Fig 8: DFA geometry & separation", fig8_path)
    plot_fig10(H_tok, fy_tok, f"{label} — Fig 10: Linear decoding", fig10_path)
    return fig8_path, fig10_path, legal_rate


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Baseline i.i.d. uniform words
    rng = np.random.RandomState(SEED)
    iid_corpus = "".join(WORDS[rng.randint(len(WORDS))] for _ in range(12_500))
    iid_f8, iid_f10, iid_legal = run_condition("i.i.d. uniform words", iid_corpus, OUT_DIR / "iid")

    # 2) Hardcoded grammar (A -> B -> C -> D -> A)
    gram_corpus = generate_grammar_corpus(50_000, seed=SEED)
    gram_f8, gram_f10, gram_legal = run_condition("Hardcoded grammar (A→B→C→D→A)", gram_corpus, OUT_DIR / "grammar")

    # Stitch into 2x2 poster comparison
    import matplotlib.image as mpimg
    imgs = [
        (mpimg.imread(iid_f8), f"i.i.d. uniform words — Fig 8 (legal A→B→C→D rate: {iid_legal*100:.0f}%)"),
        (mpimg.imread(iid_f10), "i.i.d. uniform words — Fig 10: Linear decoding"),
        (mpimg.imread(gram_f8), f"Hardcoded grammar (A→B→C→D→A) — Fig 8 (legal rate: {gram_legal*100:.0f}%)"),
        (mpimg.imread(gram_f10), "Hardcoded grammar (A→B→C→D→A) — Fig 10: Linear decoding"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(26, 13.5), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "16-word vocab (seed 42): i.i.d. uniform words vs Hardcoded allowed/disallowed word transitions (A→B→C→D→A)",
        fontsize=17,
        fontweight="bold",
        y=0.985,
    )
    for ax, (im, title) in zip(axes.flat, imgs):
        ax.imshow(im)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        ax.axis("off")

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    save_path = OUT_DIR / "grammar_vs_iid_fig8_fig10.png"
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {save_path}")


if __name__ == "__main__":
    main()
