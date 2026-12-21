"""Figures for run_dale_7word.py: weight matrices (Dale check) and the 7-word demo.

Reads experiments/dale_7word_ns/, writes figures/weights_seed<k>.png and demo_seed<k>.png there.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from rnn.rnn_dyn import hidden_activation, stable_softmax, unpack_weight_snapshot  # noqa: E402
from vocab_diagrams import segment_corpus_by_words  # noqa: E402

ROOT = REPO / "experiments" / "dale_7word_ns"
RED, BLUE, INK, MUTED = "#B2182B", "#2166AC", "#222222", "#666666"
DEMO_WORDS = ["plate", "cat", "slum", "ate", "plum", "hat", "slate", "cat", "plum"]
BURN_WORDS = ["hat", "slate", "plum", "cat", "ate", "slum"]


def load(condition: str, seed: int) -> dict:
    z = dict(np.load(ROOT / condition / f"model_seed{seed}.npz", allow_pickle=True))
    order = np.argsort([str(c) for c in z["chars"]])
    z["order"], z["letters"] = order, [str(z["chars"][i]) for i in order]
    return z


def final_weights(z: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (z["weights_input_to_hidden"], z["weights_hidden_to_hidden"], z["weights_hidden_to_output"])


def plot_weights(seed: int, out: Path) -> None:
    dale, relu = load("dale", seed), load("relu", seed)
    initial = unpack_weight_snapshot(dale["weight_snap_outgoing"][0], 50, len(dale["chars"]))
    n_e = int((dale["dale_sign"] > 0).sum())
    rows = [("Dale, before training", initial, dale), ("Dale, trained", final_weights(dale), dale),
            ("Control: unconstrained ReLU, trained", final_weights(relu), relu)]
    fig = plt.figure(figsize=(13, 16), facecolor="white")
    sub = fig.subfigures(3, 1, hspace=0.02)
    for r, (name, (wi, wh, wo), z) in enumerate(rows):
        is_dale, o, letters = r < 2, z["order"], z["letters"]
        sub[r].suptitle(name, fontsize=15, fontweight="bold", x=0.02, ha="left")
        axs = sub[r].subplots(1, 3, width_ratios=[1.1, 3, 3])
        sub[r].subplots_adjust(left=0.06, right=0.95, top=0.80, bottom=0.12, wspace=0.32)
        mats = [(wi[:, o], "Input → hidden", "from letter", "to hidden unit"),
                (wh, "Hidden → hidden", "from hidden unit", "to hidden unit"),
                (wo[o], "Hidden → output", "from hidden unit", "to letter")]
        for k, (ax, (m, title, xl, yl)) in enumerate(zip(axs, mats)):
            v = np.percentile(np.abs(m), 99)
            im = ax.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto", interpolation="nearest")
            ax.set_title(f"{title}\nmin {m.min():.3g}, max {m.max():.3g}", fontsize=11, color=INK)
            ax.set_xlabel(xl, fontsize=11); ax.set_ylabel(yl, fontsize=11)
            if k == 0:
                ax.set_xticks(range(len(letters)), letters)
            if k == 2:
                ax.set_yticks(range(len(letters)), letters)
            if is_dale and k > 0:
                ax.axvline(n_e - 0.5, color=INK, lw=1.2)
                ax.set_xticks([0, 10, 20, 30, 39, 49])
                ax.set_xlabel(f"from hidden unit  (E: 0–{n_e-1} | I: {n_e}–49)", fontsize=11)
            if is_dale and k < 2:
                ax.axhline(n_e - 0.5, color=INK, lw=1.2, ls=":")
            cb = sub[r].colorbar(im, ax=ax, fraction=0.05 if k else 0.12, pad=0.03, extend="both")
            cb.ax.tick_params(labelsize=8)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def run_demo(z: dict) -> tuple[np.ndarray, np.ndarray, str]:
    """Teacher-forced pass over DEMO_WORDS after a burn-in; returns rates, P(next), text."""
    wi, wh, wo = final_weights(z)
    index = {str(c): i for i, c in enumerate(z["chars"])}
    h = np.zeros((wh.shape[0], 1))
    burn, text = "".join(BURN_WORDS), "".join(DEMO_WORDS)
    hs, ps = [], []
    for ch in burn + text:
        h = hidden_activation(wi[:, [index[ch]]] + wh @ h + z["bias_hidden"], use_relu=True)
        hs.append(h.ravel()); ps.append(stable_softmax(wo @ h + z["bias_output"]).ravel())
    return np.array(hs)[len(burn):], np.array(ps)[len(burn):][:, z["order"]], text


def draw_sample(ax, label: str, text: str, vocab: set[str]) -> None:
    ax.axis("off"); ax.set_xlim(0, 80); ax.set_ylim(0, 1)
    ax.text(0, 0.98, label, fontsize=11, fontweight="bold", va="top")
    x = 0
    for _, _, seg in segment_corpus_by_words(text, vocab):
        ok = seg in vocab
        for ch in seg:
            if x >= 78:
                return
            if ok:
                ax.add_patch(Rectangle((x, 0.05), 1, 0.45, color="#D9EAD9", lw=0))
            ax.text(x + 0.5, 0.27, ch, family="monospace", fontsize=11, ha="center", va="center",
                    color=INK if ok else RED)
            x += 1
        if ok:
            ax.plot([x, x], [0.05, 0.5], color="white", lw=2)


def plot_demo(seed: int, out: Path) -> None:
    z = load("dale", seed)
    vocab = {str(w) for w in z["vocab_words"]}
    its = z["metric_iterations"]
    hs, ps, text = run_demo(z)
    n_e = int((z["dale_sign"] > 0).sum())
    fig = plt.figure(figsize=(14, 15), facecolor="white")
    gs = fig.add_gridspec(5, 2, height_ratios=[2.2, 0.65, 0.65, 4.2, 2.4], hspace=0.42, wspace=0.18,
                          left=0.07, right=0.90, top=0.93, bottom=0.05)
    fig.suptitle(f"Dale's-law RNN on the 7 words: {', '.join(sorted(vocab))}  (seed {seed})",
                 fontsize=15, fontweight="bold", x=0.07, ha="left")
    n_char = np.array([len(w) for w in sorted(vocab)]).sum()
    floor = len(vocab) * np.log(len(vocab)) / n_char
    for col, (y, title, ref, ref_label) in enumerate([
        (100 * z["metric_word_error_frac"], "Generated letters outside real words (%)", 3, "3% target"),
        (z["metric_val_ce"], "Validation cross-entropy (nats/letter)", floor, f"best possible, {floor:.3f}"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        ax.plot(its, y, color=BLUE, lw=2)
        ax.axhline(ref, color=MUTED, lw=1, ls="--")
        ax.text(0, ref, ref_label, fontsize=10, color=MUTED, va="bottom")
        ax.set_title(title, fontsize=12, loc="left"); ax.set_xlabel("training step")
        ax.set_ylim(bottom=0); ax.spines[["top", "right"]].set_visible(False)
    rollouts = [str(t) for t in z["metric_rollout_samples"]]
    draw_sample(fig.add_subplot(gs[1, :]), "Generated text before training (green = real word, red = not)",
                rollouts[0], vocab)
    draw_sample(fig.add_subplot(gs[2, :]), "Generated text after training", rollouts[-1], vocab)

    boundaries = np.cumsum([len(w) for w in DEMO_WORDS])[:-1] - 0.5
    ax = fig.add_subplot(gs[3, :])
    peak = lambda idx: idx[np.argsort(np.argmax(hs[:, idx], axis=0), kind="stable")]  # noqa: E731
    order = np.r_[peak(np.arange(n_e)), peak(np.arange(n_e, hs.shape[1]))]
    im = ax.imshow(hs[:, order].T, aspect="auto", cmap="Greys", vmin=0,
                   vmax=np.percentile(hs, 99), interpolation="nearest")
    ax.axhline(n_e - 0.5, color=RED, lw=1.5)
    ax.set_yticks([n_e / 2, (n_e + hs.shape[1]) / 2], [f"E units ({n_e})", f"I units ({hs.shape[1]-n_e})"],
                  rotation=90, va="center", fontsize=11)
    ax.set_title("Hidden activity while reading a test stream (units sorted by time of peak, within E and I)",
                 fontsize=12, loc="left")
    cb = fig.colorbar(im, cax=fig.add_axes([0.915, ax.get_position().y0, 0.012, ax.get_position().height]), extend="max")
    cb.set_label("rate (ReLU)")
    ax2 = fig.add_subplot(gs[4, :])
    im = ax2.imshow(ps.T, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax2.scatter(range(len(text) - 1), [z["letters"].index(c) for c in text[1:]], s=26, color="#E8590C",
                edgecolors="white", linewidths=0.8)
    ax2.set_yticks(range(len(z["letters"])), z["letters"])
    ax2.set_title("Predicted next letter (orange dot = letter that actually came next)", fontsize=12, loc="left")
    ax2.set_xlabel("letter being read")
    cb = fig.colorbar(im, cax=fig.add_axes([0.915, ax2.get_position().y0, 0.012, ax2.get_position().height]))
    cb.set_label("probability")
    for a in (ax, ax2):
        a.set_xticks(range(len(text)), list(text), fontsize=12)
        for b in boundaries:
            a.axvline(b, color=MUTED, lw=0.9, ls=":")
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    plot_weights(a.seed, out / f"weights_seed{a.seed}.png")
    plot_demo(a.seed, out / f"demo_seed{a.seed}.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
