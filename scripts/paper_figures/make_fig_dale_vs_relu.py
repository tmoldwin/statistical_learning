"""Compare unconstrained ReLU vs Dale's-law ReLU on the 7-word lexicon (init vs final)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from rnn.rnn_dyn import hidden_activation  # noqa: E402

WORDS = ["ate", "cat", "hat", "plate", "plum", "slate", "slum"]
OUT = REPO / "paper" / "figures" / "dale" / "fig_dale_vs_relu_si.jpg"


def rollout_metrics(Wxh, Whh, bh, chars, use_relu):
    c2i = {c: i for i, c in enumerate(chars)}
    H = bh.shape[0]
    h = np.zeros(H)
    hs, labels = [], []
    rng = np.random.default_rng(0)
    for k in range(2100):
        w = WORDS[int(rng.integers(len(WORDS)))]
        for j, ch in enumerate(w):
            pre = Wxh[:, c2i[ch]] + Whh @ h + bh
            h = hidden_activation(pre, use_relu=use_relu)
            if k >= 100:
                hs.append(h.copy())
                labels.append(w[: j + 1])
    hs = np.array(hs)
    labels = np.array(labels)
    zero_frac = float(np.mean(hs == 0))
    uniq = np.unique(labels)
    sis = []
    for u in range(H):
        r = hs[:, u]
        means = np.array([np.mean(r[labels == s]) for s in uniq])
        idx = int(np.argmax(means))
        r_pref = means[idx]
        r_rest = float(np.mean(np.delete(means, idx)))
        denom = abs(r_pref) + abs(r_rest)
        sis.append((r_pref - r_rest) / denom if denom > 1e-12 else 0.0)
    sis = np.array(sis)
    return float(np.mean(sis)), float(np.mean(sis > 0.8)) * 100.0, zero_frac


def load_condition(cond: str, seeds: tuple[int, ...], dale: bool):
    rows = []
    for s in seeds:
        path = REPO / "experiments" / "dale_7word_ns" / cond / f"model_seed{s}.npz"
        z = np.load(path, allow_pickle=True)
        chars = list(z["chars"])
        H, V = z["weights_input_to_hidden"].shape
        rng = np.random.default_rng(s)
        Wxh0 = rng.normal(0.0, 0.01, (H, V))
        Whh0 = rng.normal(0.0, 0.01, (H, H))
        if dale:
            sign = z["dale_sign"]
            Wxh0 = np.abs(Wxh0)
            Whh0 = np.abs(Whh0) * sign[None, :]
        bh0 = np.zeros(H)
        si0, hi0, z0 = rollout_metrics(Wxh0, Whh0, bh0, chars, True)
        si1, hi1, z1 = rollout_metrics(
            z["weights_input_to_hidden"],
            z["weights_hidden_to_hidden"],
            z["bias_hidden"].reshape(-1),
            chars,
            True,
        )
        rows.append((s, si0, si1, hi0, hi1, z0, z1))
    return rows


def main():
    relu_rows = load_condition("relu", (1, 2, 3), dale=False)
    dale_rows = load_condition("dale", (1, 2, 3, 5, 7), dale=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), constrained_layout=True)
    panels = [
        (0, "A. Mean prefix-state SI", "mean SI", (1, 2), (0.28, 0.78)),
        (1, "B. Activity sparsity", "fraction of zero units", (5, 6), (-0.04, 0.62)),
        (2, "C. High-selectivity units", "units with SI > 0.8 (%)", (3, 4), (-2, 33)),
    ]
    c_relu = "#4E79A7"
    c_dale = "#E15759"

    for idx, title, ylabel, (i0, i1), ylim in panels:
        ax = axes[idx]
        for r in relu_rows:
            ax.plot([0, 1], [r[i0], r[i1]], color=c_relu, alpha=0.55, lw=1.6, marker="o", ms=5)
        for r in dale_rows:
            ax.plot([0, 1], [r[i0], r[i1]], color=c_dale, alpha=0.55, lw=1.6, marker="o", ms=5)

        ax.plot([0, 1], [np.mean([r[i0] for r in relu_rows]), np.mean([r[i1] for r in relu_rows])],
                color=c_relu, lw=2.8, marker="o", ms=7, label="Unconstrained ReLU (n=3)")
        ax.plot([0, 1], [np.mean([r[i0] for r in dale_rows]), np.mean([r[i1] for r in dale_rows])],
                color=c_dale, lw=2.8, marker="o", ms=7, label="Dale's-law ReLU (n=5)")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["init", "trained"])
        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", loc="left")
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.suptitle("7-word lexicon: Dale's law + E-only readout drives selectivity and sparsity gains during training",
                 fontsize=11, fontweight="bold")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
