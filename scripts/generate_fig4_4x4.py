"""Generate 4x4 Figure 4: labeled prefix + open-loop word trajectories (rows 1-2)
and long unlabeled closed-loop trajectories colored by position-from-start (rows 3-4)
across 4 mixed-length vocabularies (DFA 7, 8, 15, 23) and 2 random seeds.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parents[1]
OUT_PATH = REPO / "paper" / "figures" / "demo" / "fig_word_trajectories.jpg"

VOCABS = [
    ("r02", "DFA=7 · 2w", ["pet", "mine"]),
    ("r04", "DFA=8 · 3w", ["bat", "pan", "jar"]),
    ("r06", "DFA=15 · 4w", ["bet", "sake", "gleam", "cement"]),
    ("r11", "DFA=23 · 6w", ["ban", "hate", "mine", "steam", "faster", "talent"]),
]
SEEDS = [1, 2]

# Clean, colorblind-friendly palette for position from word start (pos 0..5)
POS_COLORS = [
    "#1f77b4",  # pos 0 (word start) - blue
    "#2ca02c",  # pos 1 - green
    "#ff7f0e",  # pos 2 - orange
    "#d62728",  # pos 3 - red
    "#9467bd",  # pos 4 - purple
    "#8c564b",  # pos 5 - brown
]

WORD_COLORS = [
    "#e15759", "#4e79a7", "#59a14f", "#edc948", "#b07aa1", "#f28e2b",
]


def train_rnn(text: str, words: list[str], seed: int, hidden_size: int = 100) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    chars = sorted(set(text))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}
    V = len(chars)
    data = torch.tensor([c2i[c] for c in text], dtype=torch.long, device=device)

    rnn = torch.nn.RNN(V, hidden_size, nonlinearity="tanh", batch_first=True).to(device)
    head = torch.nn.Linear(hidden_size, V).to(device)
    for p in rnn.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, 0.0, 0.05)
        else:
            torch.nn.init.zeros_(p)
    torch.nn.init.normal_(head.weight, 0.0, 0.05)
    torch.nn.init.zeros_(head.bias)

    params = list(rnn.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.015, weight_decay=1e-4)

    seq_len = 24
    batch_size = 64
    max_steps = 500 if len(words) <= 4 else 800
    n_tok = len(data) - seq_len - 1
    eye = torch.eye(V, device=device)

    for step in range(1, max_steps + 1):
        starts = torch.randint(0, n_tok, (batch_size,), device=device)
        idx = starts.unsqueeze(1) + torch.arange(seq_len + 1, device=device).unsqueeze(0)
        batch = data[idx]  # (B, T+1)
        x_oh = eye[batch[:, :-1]]  # (B, T, V)
        out, _ = rnn(x_oh)
        if step < max_steps - 100:
            out = F.dropout(out, p=0.15, training=True)
        logits = head(out)
        loss = F.cross_entropy(logits.reshape(-1, V), batch[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    b_h = (rnn.bias_ih_l0 + rnn.bias_hh_l0).detach().cpu().numpy()
    return {
        "W_ih": rnn.weight_ih_l0.detach().cpu().numpy(),
        "W_hh": rnn.weight_hh_l0.detach().cpu().numpy(),
        "W_ho": head.weight.detach().cpu().numpy(),
        "b_h": b_h,
        "b_o": head.bias.detach().cpu().numpy(),
        "c2i": c2i,
        "i2c": i2c,
        "words": words,
    }


def teacher_force_prefixes(model: dict, words: list[str], n_words_stream: int = 250, seed: int = 0):
    rng = np.random.default_rng(seed + 100)
    seq_words = [words[i] for i in rng.integers(0, len(words), size=n_words_stream)]
    W_ih, W_hh, b_h = model["W_ih"], model["W_hh"], model["b_h"]
    c2i = model["c2i"]
    H = W_hh.shape[0]
    h = np.zeros(H)

    prefix_states: dict[str, list[np.ndarray]] = {}
    all_h = []
    for wi, w in enumerate(seq_words):
        for pos, ch in enumerate(w):
            h = np.tanh(W_ih[:, c2i[ch]] + W_hh @ h + b_h)
            if wi >= 20:  # burn-in
                pref = w[: pos + 1]
                prefix_states.setdefault(pref, []).append(h.copy())
                all_h.append(h.copy())
    mean_prefix = {p: np.mean(vs, axis=0) for p, vs in prefix_states.items()}
    return mean_prefix, np.asarray(all_h)


def closed_loop_rollout(model: dict, n_steps: int = 180, seed: int = 0, temperature: float = 0.85):
    rng = np.random.default_rng(seed + 999)
    W_ih, W_hh, W_ho = model["W_ih"], model["W_hh"], model["W_ho"]
    b_h, b_o = model["b_h"], model["b_o"]
    c2i, i2c, words = model["c2i"], model["i2c"], model["words"]
    H = W_hh.shape[0]
    h = np.zeros(H)

    # Warm up on 6 valid words so we start cleanly on the attractor
    warmup = "".join(words[i % len(words)] for i in range(6))
    for ch in warmup:
        h = np.tanh(W_ih[:, c2i[ch]] + W_hh @ h + b_h)

    hs = []
    chars_gen = []
    for _ in range(n_steps):
        logits = (W_ho @ h + b_o) / temperature
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= probs.sum()
        nxt = int(rng.choice(len(probs), p=probs))
        ch = i2c[nxt]
        h = np.tanh(W_ih[:, nxt] + W_hh @ h + b_h)
        hs.append(h.copy())
        chars_gen.append(ch)

    gen_str = "".join(chars_gen)
    # Segment generated stream greedily (longest matching word) to assign position-from-start
    sorted_words = sorted(words, key=len, reverse=True)
    pos_from_start = [-1] * len(gen_str)
    i = 0
    while i < len(gen_str):
        matched = False
        for w in sorted_words:
            if gen_str.startswith(w, i):
                for k in range(len(w)):
                    pos_from_start[i + k] = k
                i += len(w)
                matched = True
                break
        if not matched:
            i += 1

    valid_frac = sum(p >= 0 for p in pos_from_start) / max(1, len(pos_from_start))
    return np.asarray(hs), pos_from_start, valid_frac


def draw_directed_seg(ax, p0, p1, color, lw=1.6, alpha=0.85, arrow_size=8.5, zorder=2):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linewidth=lw, alpha=alpha, zorder=zorder)
    mid = 0.55 * p1 + 0.45 * p0
    d = p1 - p0
    norm = np.linalg.norm(d)
    if norm > 1e-3:
        ax.annotate(
            "",
            xy=(mid[0] + 0.01 * d[0], mid[1] + 0.01 * d[1]),
            xytext=(mid[0] - 0.01 * d[0], mid[1] - 0.01 * d[1]),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=0, mutation_scale=arrow_size, alpha=alpha),
            zorder=zorder + 1,
        )


def main() -> None:
    print("Training 4 vocabularies x 2 seeds...")
    results = {}
    for col, (run_id, title, words) in enumerate(VOCABS):
        txt = (REPO / "experiments/comparisons/mixed_vocab_dfa_ns/checkpoints" / run_id / "input.txt").read_text(encoding="utf-8").strip()
        for seed in SEEDS:
            model = train_rnn(txt, words, seed=seed, hidden_size=100)
            mean_pref, all_h = teacher_force_prefixes(model, words, seed=seed)
            pca = PCA(n_components=2).fit(all_h)
            pref_2d = {p: pca.transform(v[None, :])[0] for p, v in mean_pref.items()}
            cl_h, cl_pos, vfrac = closed_loop_rollout(model, n_steps=160, seed=seed)
            cl_2d = pca.transform(cl_h)
            print(f"  {run_id} ({title}) seed {seed}: closed-loop valid={vfrac:.1%}, EVR={pca.explained_variance_ratio_.sum():.1%}")
            results[(col, seed)] = (pref_2d, cl_2d, cl_pos, words)

    # Plot 4 rows x 4 columns
    fig, axes = plt.subplots(4, 4, figsize=(16.5, 14.5), constrained_layout=False)
    fig.patch.set_facecolor("white")

    # Color map for prefix dots (consistent per prefix group)
    cmap_pref = plt.get_cmap("tab20")

    for col, (run_id, title, words) in enumerate(VOCABS):
        for s_idx, seed in enumerate(SEEDS):
            pref_2d, cl_2d, cl_pos, wlist = results[(col, seed)]

            # Compute shared axis limits per (col, seed) so open-loop & closed-loop match 1:1!
            all_pts = np.vstack([np.array(list(pref_2d.values())), cl_2d])
            x_min, x_max = all_pts[:, 0].min(), all_pts[:, 0].max()
            y_min, y_max = all_pts[:, 1].min(), all_pts[:, 1].max()
            x_pad = 0.14 * (x_max - x_min + 1e-6)
            y_pad = 0.14 * (y_max - y_min + 1e-6)
            xlim = (x_min - x_pad, x_max + x_pad)
            ylim = (y_min - y_pad, y_max + y_pad)

            # --- Row 0 & 1: Labeled prefixes + open-loop word trajectories ---
            ax_top = axes[s_idx, col]
            ax_top.set_facecolor("white")
            ax_top.grid(True, linestyle=":", alpha=0.35, linewidth=0.7)
            for wi, w in enumerate(wlist):
                wcol = WORD_COLORS[wi % len(WORD_COLORS)]
                pts = [pref_2d[w[: k + 1]] for k in range(len(w))]
                for k in range(len(pts) - 1):
                    draw_directed_seg(ax_top, pts[k], pts[k + 1], wcol, lw=1.9, alpha=0.88, arrow_size=11.5, zorder=2)

            # Plot prefix nodes & compact non-overlapping labels
            prefs_sorted = sorted(pref_2d.keys(), key=lambda p: (len(p), p))
            for pi, p in enumerate(prefs_sorted):
                xy = pref_2d[p]
                is_word = p in wlist
                dot_col = "#57787E" if is_word else cmap_pref(pi % 20)
                ax_top.scatter(xy[0], xy[1], s=42 if is_word else 30, color=dot_col, edgecolors="#222", linewidths=0.7, zorder=4)
                # Only label if <= 4 words OR key prefixes/words in 6-word vocab to keep clean
                if len(wlist) <= 4 or is_word or len(p) == 1 or len(p) == 2:
                    dx = 0.025 * (x_max - x_min) * (1 if xy[0] >= 0 else -1)
                    dy = 0.025 * (y_max - y_min) * (1 if (pi % 2 == 0) else -1)
                    ax_top.text(
                        xy[0] + dx, xy[1] + dy, p,
                        fontsize=7.5 if len(wlist) <= 4 else 6.8,
                        fontweight="bold" if is_word else "normal",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=dot_col, lw=0.8, alpha=0.88),
                        zorder=5,
                    )

            ax_top.set_xlim(xlim)
            ax_top.set_ylim(ylim)
            ax_top.spines["top"].set_visible(False)
            ax_top.spines["right"].set_visible(False)
            if s_idx == 0:
                ax_top.set_title(title, fontsize=12, fontweight="bold", pad=8)
            if col == 0:
                ax_top.set_ylabel(f"seed {seed}\nPC2", fontsize=10, fontweight="bold")
            else:
                ax_top.set_yticklabels([])
            ax_top.set_xticklabels([])

            # --- Row 2 & 3: Long closed-loop rollout (unlabeled), arrows colored by position from start ---
            ax_bot = axes[2 + s_idx, col]
            ax_bot.set_facecolor("white")
            ax_bot.grid(True, linestyle=":", alpha=0.35, linewidth=0.7)

            for t in range(len(cl_2d) - 1):
                p_from = cl_pos[t]
                p_to = cl_pos[t + 1]
                # Cross-word jump (end -> start pos 0): dashed grey; in-word step: colored by position from start
                if p_to == 0:
                    ax_bot.plot(
                        [cl_2d[t, 0], cl_2d[t + 1, 0]],
                        [cl_2d[t, 1], cl_2d[t + 1, 1]],
                        color="#999999", linestyle=":", linewidth=1.0, alpha=0.45, zorder=1,
                    )
                else:
                    c_idx = max(0, min(len(POS_COLORS) - 1, p_from if p_from >= 0 else 0))
                    draw_directed_seg(
                        ax_bot, cl_2d[t], cl_2d[t + 1],
                        POS_COLORS[c_idx], lw=1.45, alpha=0.58, arrow_size=9.5, zorder=2,
                    )

            ax_bot.set_xlim(xlim)
            ax_bot.set_ylim(ylim)
            ax_bot.spines["top"].set_visible(False)
            ax_bot.spines["right"].set_visible(False)
            if col == 0:
                ax_bot.set_ylabel(f"seed {seed}\nPC2", fontsize=10, fontweight="bold")
            else:
                ax_bot.set_yticklabels([])
            if s_idx == 1:
                ax_bot.set_xlabel("PC1", fontsize=10, fontweight="bold")
            else:
                ax_bot.set_xticklabels([])

    # Section labels A (rows 1-2) and B (rows 3-4) with zero overlap
    fig.subplots_adjust(left=0.065, right=0.985, top=0.915, bottom=0.105, wspace=0.12, hspace=0.16)
    for r in (2, 3):
        for c in range(4):
            pos = axes[r, c].get_position()
            axes[r, c].set_position([pos.x0, pos.y0 - 0.036, pos.width, pos.height])

    fig.text(0.015, 0.982, "A", fontsize=18, fontweight="bold", va="top")
    fig.text(0.042, 0.980, "Averaged prefix states and word trajectories (2 seeds)", fontsize=13, fontweight="bold", va="top", color="#222")
    fig.text(0.015, 0.488, "B", fontsize=18, fontweight="bold", va="top")
    fig.text(0.042, 0.486, "Long closed-loop rollouts (160 steps, unlabeled; arrows colored by position from word start)", fontsize=13, fontweight="bold", va="top", color="#222")

    # Shared legend for position from word start cleanly below PC1
    handles = [
        Line2D([0], [0], color=POS_COLORS[k], lw=2.6, label=f"pos {k} → {k+1}")
        for k in range(5)
    ] + [
        Line2D([0], [0], color="#999999", lw=1.8, ls=":", label="word end → next start")
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.52, 0.008),
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
