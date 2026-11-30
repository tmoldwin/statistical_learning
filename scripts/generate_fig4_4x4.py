"""Generate 2x4 Figure 4: long closed-loop rollouts colored by position-from-start
with prefix labels overlaid, across 4 mixed-length vocabularies (DFA 8, 15, 23, 30)
and 2 independent random seeds.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parents[1]
OUT_PATH = REPO / "paper" / "figures" / "demo" / "fig04_closed_loop_2x4.jpg"

VOCABS = [
    ("r04", "DFA=8 · 3w", ["bat", "pan", "jar"]),
    ("r06", "DFA=15 · 4w", ["bet", "sake", "gleam", "cement"]),
    ("r11", "DFA=23 · 6w", ["ban", "hate", "mine", "steam", "faster", "talent"]),
    (
        "r26",
        "DFA=30 · 14w",
        [
            "cat", "jar", "man", "tar", "hate", "mate", "sake",
            "tank", "hound", "mister", "nation", "ration", "sister", "sought",
        ],
    ),
]
SEEDS = [1, 2]

POS_COLORS = [
    "#1f77b4",  # pos 0 -> 1 (blue)
    "#2ca02c",  # pos 1 -> 2 (green)
    "#ff7f0e",  # pos 2 -> 3 (orange)
    "#d62728",  # pos 3 -> 4 (red)
    "#9467bd",  # pos 4 -> 5 (purple)
    "#8c564b",  # pos 5 -> 6 (brown)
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
    if len(words) <= 4:
        max_steps = 500
    elif len(words) <= 6:
        max_steps = 800
    else:
        max_steps = 1500
    n_tok = len(data) - seq_len - 1
    eye = torch.eye(V, device=device)

    for step in range(1, max_steps + 1):
        starts = torch.randint(0, n_tok, (batch_size,), device=device)
        idx = starts.unsqueeze(1) + torch.arange(seq_len + 1, device=device).unsqueeze(0)
        batch = data[idx]
        x_oh = eye[batch[:, :-1]]
        out, _ = rnn(x_oh)
        if step < max_steps - 150:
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


def teacher_force_prefixes(model: dict, words: list[str], n_words_stream: int = 350, seed: int = 0):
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
            if wi >= 25:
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

    warmup = "".join(words[i % len(words)] for i in range(8))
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


def draw_directed_seg(ax, p0, p1, color, lw=1.45, alpha=0.58, arrow_size=9.5, zorder=2):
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
    print("Training 4 vocabularies (DFA 8, 15, 23, 30) x 2 seeds...")
    results = {}
    for col, (run_id, title, words) in enumerate(VOCABS):
        txt = (
            REPO / "experiments/comparisons/mixed_vocab_dfa_ns/checkpoints" / run_id / "input.txt"
        ).read_text(encoding="utf-8").strip()
        for seed in SEEDS:
            model = train_rnn(txt, words, seed=seed, hidden_size=100)
            mean_pref, all_h = teacher_force_prefixes(model, words, seed=seed)
            pca = PCA(n_components=2).fit(all_h)
            pref_2d = {p: pca.transform(v[None, :])[0] for p, v in mean_pref.items()}
            cl_h, cl_pos, vfrac = closed_loop_rollout(model, n_steps=160, seed=seed)
            cl_2d = pca.transform(cl_h)
            print(
                f"  {run_id} ({title}) seed {seed}: closed-loop valid={vfrac:.1%}, "
                f"EVR={pca.explained_variance_ratio_.sum():.1%}",
                flush=True,
            )
            results[(col, seed)] = (pref_2d, cl_2d, cl_pos, words)

    # 2 rows (seed 1, seed 2) x 4 columns (DFA 8, 15, 23, 30)
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2), constrained_layout=False)
    fig.patch.set_facecolor("white")

    for col, (run_id, title, words) in enumerate(VOCABS):
        for s_idx, seed in enumerate(SEEDS):
            pref_2d, cl_2d, cl_pos, wlist = results[(col, seed)]
            ax = axes[s_idx, col]
            ax.set_facecolor("white")
            ax.grid(True, linestyle=":", alpha=0.35, linewidth=0.7)

            all_pts = np.vstack([np.array(list(pref_2d.values())), cl_2d])
            x_min, x_max = all_pts[:, 0].min(), all_pts[:, 0].max()
            y_min, y_max = all_pts[:, 1].min(), all_pts[:, 1].max()
            x_span = x_max - x_min + 1e-6
            y_span = y_max - y_min + 1e-6
            x_pad = 0.14 * x_span
            y_pad = 0.14 * y_span
            ax.set_xlim(x_min - x_pad, x_max + x_pad)
            ax.set_ylim(y_min - y_pad, y_max + y_pad)

            # 1. Draw long closed-loop trajectories colored by position from word start
            for t in range(len(cl_2d) - 1):
                p_from = cl_pos[t]
                p_to = cl_pos[t + 1]
                if p_to == 0:
                    ax.plot(
                        [cl_2d[t, 0], cl_2d[t + 1, 0]],
                        [cl_2d[t, 1], cl_2d[t + 1, 1]],
                        color="#999999", linestyle=":", linewidth=1.0, alpha=0.42, zorder=1,
                    )
                else:
                    c_idx = max(0, min(len(POS_COLORS) - 1, p_from if p_from >= 0 else 0))
                    draw_directed_seg(
                        ax, cl_2d[t], cl_2d[t + 1],
                        POS_COLORS[c_idx], lw=1.35, alpha=0.52, arrow_size=8.8, zorder=2,
                    )

            # 2. Overlay prefix nodes & decluttered boxed prefix labels
            word_set = set(wlist)
            # Prioritize completed words, then 1-char starts, then longer prefixes
            prefs_ordered = sorted(
                pref_2d.keys(),
                key=lambda p: (0 if p in word_set else (1 if len(p) == 1 else 2), len(p), p),
            )
            placed_norm: list[tuple[float, float]] = []
            # Tighter declutter threshold for larger vocabularies so labels remain super readable
            min_dist = 0.055 if len(wlist) <= 4 else (0.105 if len(wlist) <= 6 else 0.135)
            max_labels = 99 if len(wlist) <= 4 else (18 if len(wlist) <= 6 else 16)
            n_labeled = 0

            for p in prefs_ordered:
                xy = pref_2d[p]
                is_word = p in word_set
                pos_idx = len(p) - 1
                dot_col = "#3a575c" if is_word else POS_COLORS[min(pos_idx, len(POS_COLORS) - 1)]
                ax.scatter(
                    xy[0], xy[1],
                    s=34 if is_word else 22,
                    color=dot_col, edgecolors="white", linewidths=0.7, zorder=4,
                )

                nx = (xy[0] - x_min) / x_span
                ny = (xy[1] - y_min) / y_span
                too_close = any(
                    ((nx - px) ** 2 + (ny - py) ** 2) ** 0.5 < min_dist
                    for px, py in placed_norm
                )
                if not too_close and n_labeled < max_labels:
                    placed_norm.append((nx, ny))
                    n_labeled += 1
                    ax.text(
                        xy[0], xy[1] + 0.025 * y_span, p,
                        fontsize=7.8 if len(wlist) <= 4 else 7.0,
                        fontweight="bold" if is_word else "normal",
                        color="#111111",
                        ha="center", va="bottom",
                        bbox=dict(
                            boxstyle="round,pad=0.14",
                            fc="white",
                            ec=dot_col,
                            lw=0.85,
                            alpha=0.86,
                        ),
                        zorder=5,
                    )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if s_idx == 0:
                ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
            if col == 0:
                ax.set_ylabel(f"seed {seed}\nPC2", fontsize=10.5, fontweight="bold")
            else:
                ax.set_yticklabels([])
            if s_idx == 1:
                ax.set_xlabel("PC1", fontsize=10.5, fontweight="bold")
            else:
                ax.set_xticklabels([])

    fig.subplots_adjust(left=0.06, right=0.988, top=0.905, bottom=0.145, wspace=0.10, hspace=0.14)
    fig.suptitle(
        "Closed-loop word trajectories (160 steps) colored by position from word start · DFA 8–30 · 2 seeds",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
        color="#1f2328",
    )

    handles = [
        Line2D([0], [0], color=POS_COLORS[k], lw=2.8, label=f"pos {k} → {k+1}")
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
        bbox_to_anchor=(0.52, 0.015),
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
