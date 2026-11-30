"""Generate 4x4 Figure 4 across 4 mixed-length vocabularies (DFA 8, 15, 23, 30) x 2 seeds:
  - Panel A (rows 1-2): Averaged prefix states only (every prefix labeled via
    non-overlapping callout fliers with thin leader lines).
  - Panel B (rows 3-4): Long 160-step closed-loop trajectories only (unlabeled,
    in-word arrows colored by position from word start, dotted grey word-end returns),
    in the exact same PCA plane per (vocab, seed).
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
OUT_PATH = REPO / "paper" / "figures" / "demo" / "fig04_seed_paired_4x3_with_sim.jpg"

VOCABS = [
    ("r04", "DFA=8 · 3w", ["bat", "pan", "jar"]),
    ("r06", "DFA=15 · 4w", ["bet", "sake", "gleam", "cement"]),
    ("r11", "DFA=23 · 6w", ["ban", "hate", "mine", "steam", "faster", "talent"]),
]
SEEDS = [1, 2]

POS_COLORS = [
    "#1f77b4",  # pos 0 (start) - blue
    "#2ca02c",  # pos 1 - green
    "#ff7f0e",  # pos 2 - orange
    "#d62728",  # pos 3 - red
    "#9467bd",  # pos 4 - purple
    "#8c564b",  # pos 5 - brown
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
    max_steps = 500 if len(words) <= 4 else (800 if len(words) <= 6 else 1500)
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
    return mean_prefix, prefix_states, np.asarray(all_h)


def resample_trajectory(traj: np.ndarray, n_pts: int = 12) -> np.ndarray:
    """Linearly resample an (L, H) word trajectory to fixed length (n_pts, H) so words of different lengths are comparable."""
    L, H = traj.shape
    t_old = np.linspace(0.0, 1.0, L)
    t_new = np.linspace(0.0, 1.0, n_pts)
    out = np.empty((n_pts, H), dtype=float)
    for j in range(H):
        out[:, j] = np.interp(t_new, t_old, traj[:, j])
    return out.reshape(-1)


def closed_loop_rollout(model: dict, n_steps: int = 160, seed: int = 0, temperature: float = 0.85):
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
    word_vecs: list[tuple[str, np.ndarray]] = []
    hs_arr = np.asarray(hs)
    i = 0
    while i < len(gen_str):
        matched = False
        for w in sorted_words:
            if gen_str.startswith(w, i):
                for k in range(len(w)):
                    pos_from_start[i + k] = k
                word_vecs.append((w, resample_trajectory(hs_arr[i : i + len(w)], n_pts=12)))
                i += len(w)
                matched = True
                break
        if not matched:
            i += 1

    # Pairwise time-normalized trajectory cosine similarity: within same word vs between different words
    within_cos, between_cos = [], []
    if len(word_vecs) >= 2:
        M = np.vstack([v for _, v in word_vecs])
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        U = M / np.where(norms < 1e-12, 1.0, norms)
        C = U @ U.T
        for a in range(len(word_vecs)):
            for b in range(a + 1, len(word_vecs)):
                if word_vecs[a][0] == word_vecs[b][0]:
                    within_cos.append(float(C[a, b]))
                else:
                    between_cos.append(float(C[a, b]))

    valid_frac = sum(p >= 0 for p in pos_from_start) / max(1, len(pos_from_start))
    return hs_arr, pos_from_start, valid_frac, np.asarray(within_cos), np.asarray(between_cos), len(word_vecs)


def place_flier_labels(
    anchors_norm: np.ndarray,
    labels: list[str],
    char_w: float,
    box_h: float,
    n_iters: int = 350,
) -> np.ndarray:
    """Deterministic box-repulsion solver in [0, 1]x[0, 1] axis coordinates.
    Returns non-overlapping label center coordinates (N, 2).
    """
    n = len(labels)
    widths = np.array([max(2, len(s)) * char_w + 0.018 for s in labels], dtype=float)
    heights = np.full(n, box_h, dtype=float)

    # Start slightly nudged radially outward from the centroid so coincident clusters separate cleanly
    centroid = anchors_norm.mean(axis=0)
    pos = anchors_norm.copy()
    for i in range(n):
        v = pos[i] - centroid
        ang = np.arctan2(v[1], v[0]) + (i % 7 - 3) * 0.14
        r = 0.055 if n <= 20 else 0.085
        pos[i, 0] += r * np.cos(ang)
        pos[i, 1] += r * np.sin(ang)

    pad_x = 0.008
    pad_y = 0.008
    for it in range(n_iters):
        disp = np.zeros_like(pos)
        # 1. Pairwise AABB box-box repulsion
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                req_x = 0.5 * (widths[i] + widths[j]) + pad_x
                req_y = 0.5 * (heights[i] + heights[j]) + pad_y
                ov_x = req_x - abs(dx)
                ov_y = req_y - abs(dy)
                if ov_x > 0 and ov_y > 0:
                    if ov_x < ov_y:
                        sx = 1.0 if dx >= 0 else -1.0
                        if abs(dx) < 1e-6:
                            sx = 1.0 if (i % 2 == 0) else -1.0
                        shift = 0.52 * ov_x * sx
                        disp[i, 0] += shift
                        disp[j, 0] -= shift
                    else:
                        sy = 1.0 if dy >= 0 else -1.0
                        if abs(dy) < 1e-6:
                            sy = 1.0 if (i % 2 == 0) else -1.0
                        shift = 0.52 * ov_y * sy
                        disp[i, 1] += shift
                        disp[j, 1] -= shift

        # 2. Gentle spring toward own anchor (weakens near end so zero-overlap wins)
        spring = 0.045 * (1.0 - 0.7 * it / n_iters)
        disp += spring * (anchors_norm - pos)

        # 3. Mild repulsion from anchor dots so boxes don't cover dots
        dot_r_x = 0.024
        dot_r_y = 0.024
        for i in range(n):
            for j in range(n):
                dx = pos[i, 0] - anchors_norm[j, 0]
                dy = pos[i, 1] - anchors_norm[j, 1]
                ov_x = (0.5 * widths[i] + dot_r_x) - abs(dx)
                ov_y = (0.5 * heights[i] + dot_r_y) - abs(dy)
                if ov_x > 0 and ov_y > 0:
                    if ov_x < ov_y:
                        disp[i, 0] += 0.25 * ov_x * (1.0 if dx >= 0 else -1.0)
                    else:
                        disp[i, 1] += 0.25 * ov_y * (1.0 if dy >= 0 else -1.0)

        pos += disp
        # Keep boxes strictly inside [0.02, 0.98]
        for i in range(n):
            hw = 0.5 * widths[i] + 0.015
            hh = 0.5 * heights[i] + 0.015
            pos[i, 0] = np.clip(pos[i, 0], hw, 1.0 - hw)
            pos[i, 1] = np.clip(pos[i, 1], hh, 1.0 - hh)

    return pos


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
            mean_pref, raw_pref_states, all_h = teacher_force_prefixes(model, words, seed=seed)
            pca = PCA(n_components=2).fit(all_h)
            pref_2d = {p: pca.transform(v[None, :])[0] for p, v in mean_pref.items()}
            raw_pref_2d = {p: pca.transform(np.asarray(vs)) for p, vs in raw_pref_states.items()}
            cl_h, cl_pos, vfrac, w_cos, b_cos, total_w = closed_loop_rollout(model, n_steps=160, seed=seed)
            cl_2d = pca.transform(cl_h)
            print(
                f"  {run_id} ({title}) seed {seed}: {len(pref_2d)} prefixes, "
                f"closed-loop valid={vfrac:.1%}, within={w_cos.mean():.3f} vs between={b_cos.mean():.3f} ({total_w} words)",
                flush=True,
            )
            results[(col, seed)] = (pref_2d, raw_pref_2d, cl_2d, cl_pos, words, w_cos, b_cos, total_w)

    # 5 rows x 3 columns: Seed 1 (rows 0-1), Seed 2 (rows 2-3), Panel C trajectory similarity (row 4)
    fig = plt.figure(figsize=(15.0, 18.2), facecolor="white")
    gs_ab = fig.add_gridspec(4, 3, left=0.072, right=0.988, top=0.940, bottom=0.285, wspace=0.11, hspace=0.13)
    gs_c = fig.add_gridspec(1, 3, left=0.072, right=0.988, top=0.145, bottom=0.042, wspace=0.20)
    axes = np.array([[fig.add_subplot(gs_ab[r, c]) for c in range(3)] for r in range(4)])

    for col, (run_id, title, words) in enumerate(VOCABS):
        for s_idx, seed in enumerate(SEEDS):
            pref_2d, raw_pref_2d, cl_2d, cl_pos, wlist, w_cos, b_cos, total_w = results[(col, seed)]
            word_set = set(wlist)

            # Shared PCA bounds per (col, seed) with generous padding so flier labels sit cleanly around the cloud
            all_pts = np.vstack([np.array(list(pref_2d.values())), cl_2d])
            x_min, x_max = all_pts[:, 0].min(), all_pts[:, 0].max()
            y_min, y_max = all_pts[:, 1].min(), all_pts[:, 1].max()
            pad_frac = 0.28 if len(pref_2d) <= 20 else 0.36
            x_pad = pad_frac * (x_max - x_min + 1e-6)
            y_pad = pad_frac * (y_max - y_min + 1e-6)
            xlim = (x_min - x_pad, x_max + x_pad)
            ylim = (y_min - y_pad, y_max + y_pad)
            x_w = xlim[1] - xlim[0]
            y_h = ylim[1] - ylim[0]

            # --- Top row of seed pair (Row 0 for seed 1, Row 2 for seed 2): Points ONLY + EVERY prefix labeled ---
            ax_top = axes[2 * s_idx, col]
            ax_top.set_facecolor("white")
            ax_top.grid(True, linestyle=":", alpha=0.32, linewidth=0.7)
            ax_top.set_xlim(xlim)
            ax_top.set_ylim(ylim)

            prefs = sorted(pref_2d.keys(), key=lambda p: (len(p), p))
            anchors_data = np.array([pref_2d[p] for p in prefs])
            anchors_norm = np.column_stack([
                (anchors_data[:, 0] - xlim[0]) / x_w,
                (anchors_data[:, 1] - ylim[0]) / y_h,
            ])

            if len(prefs) <= 18:
                fsize, cw, bh = 11.2, 0.030, 0.076
            else:
                fsize, cw, bh = 9.8, 0.026, 0.066

            lbl_norm = place_flier_labels(anchors_norm, prefs, char_w=cw, box_h=bh, n_iters=420)
            lbl_data = np.column_stack([
                xlim[0] + lbl_norm[:, 0] * x_w,
                ylim[0] + lbl_norm[:, 1] * y_h,
            ])

            for i, p in enumerate(prefs):
                xy = anchors_data[i]
                lxy = lbl_data[i]
                is_word = p in word_set
                pos_idx = len(p) - 1
                dot_col = "#3a575c" if is_word else POS_COLORS[min(pos_idx, len(POS_COLORS) - 1)]

                # Translucent individual-repeat cloud showing tight clustering across repeated word occurrences
                pts_rep = raw_pref_2d[p]
                if len(pts_rep) > 35:
                    pts_rep = pts_rep[:35]
                ax_top.scatter(
                    pts_rep[:, 0], pts_rep[:, 1],
                    s=10, color=dot_col, alpha=0.20, edgecolors="none", zorder=2,
                )
                ax_top.scatter(
                    xy[0], xy[1],
                    s=36 if is_word else 24,
                    color=dot_col, edgecolors="#222", linewidths=0.6, zorder=4,
                )
                ax_top.annotate(
                    p,
                    xy=(xy[0], xy[1]),
                    xytext=(lxy[0], lxy[1]),
                    fontsize=fsize,
                    fontweight="bold" if is_word else "normal",
                    color="#111111",
                    ha="center", va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.12",
                        fc="white",
                        ec=dot_col,
                        lw=0.75,
                        alpha=0.92,
                    ),
                    arrowprops=dict(
                        arrowstyle="-",
                        color="#8c929a",
                        lw=0.65,
                        shrinkA=2,
                        shrinkB=3,
                    ),
                    zorder=5,
                )

            ax_top.spines["top"].set_visible(False)
            ax_top.spines["right"].set_visible(False)
            if s_idx == 0:
                ax_top.set_title(f"{title}  ({len(prefs)} prefixes)", fontsize=11.5, fontweight="bold", pad=8)
            if col == 0:
                ax_top.set_ylabel("prefix states\nPC2", fontsize=10, fontweight="bold")
            else:
                ax_top.set_yticklabels([])
            ax_top.set_xticklabels([])

            # --- Bottom row of seed pair (Row 1 for seed 1, Row 3 for seed 2): Long closed-loop trajectories ONLY ---
            ax_bot = axes[2 * s_idx + 1, col]
            ax_bot.set_facecolor("white")
            ax_bot.grid(True, linestyle=":", alpha=0.32, linewidth=0.7)

            bx_pad = 0.12 * (x_max - x_min + 1e-6)
            by_pad = 0.12 * (y_max - y_min + 1e-6)
            ax_bot.set_xlim(x_min - bx_pad, x_max + bx_pad)
            ax_bot.set_ylim(y_min - by_pad, y_max + by_pad)

            for t in range(len(cl_2d) - 1):
                p_from = cl_pos[t]
                p_to = cl_pos[t + 1]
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

            ax_bot.spines["top"].set_visible(False)
            ax_bot.spines["right"].set_visible(False)
            if col == 0:
                ax_bot.set_ylabel("closed-loop\nPC2", fontsize=10, fontweight="bold")
            else:
                ax_bot.set_yticklabels([])
            if s_idx == 1:
                ax_bot.set_xlabel("PC1", fontsize=10.5, fontweight="bold")
            else:
                ax_bot.set_xticklabels([])

    for r in (2, 3):
        for c in range(3):
            pos = axes[r, c].get_position()
            axes[r, c].set_position([pos.x0, pos.y0 - 0.025, pos.width, pos.height])

    fig.text(0.014, 0.986, "A", fontsize=19, fontweight="bold", va="top")
    fig.text(
        0.040, 0.983,
        "Seed 1: averaged prefix states + repeat clouds (top) directly above 160-step closed-loop trajectories (bottom)",
        fontsize=12.4, fontweight="bold", va="top", color="#222",
    )
    fig.text(0.014, 0.608, "B", fontsize=19, fontweight="bold", va="top")
    fig.text(
        0.040, 0.605,
        "Seed 2 (independent initialization): averaged prefix states + repeat clouds (top) above closed-loop trajectories (bottom)",
        fontsize=12.4, fontweight="bold", va="top", color="#222",
    )

    # Legend for A & B positioned cleanly between B and C
    handles = [
        Line2D([0], [0], color=POS_COLORS[k], lw=2.8, label=f"pos {k} → {k+1}")
        for k in range(5)
    ] + [
        Line2D([0], [0], color="#999999", lw=1.8, ls=":", label="word end → next start"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3a575c", markersize=8, label="completed word (accept hub)"),
    ]
    fig.legend(
        handles=handles,
        loc="center",
        ncol=7,
        frameon=False,
        fontsize=9.8,
        bbox_to_anchor=(0.52, 0.214),
    )

    # ================= PANEL C: Within-word vs Between-word trajectory cosine similarity =================
    fig.text(0.014, 0.184, "C", fontsize=19, fontweight="bold", va="top")
    fig.text(
        0.040, 0.181,
        "Trajectory similarity across closed-loop word repeats: within same word vs. between different words (time-normalized cosine, H = 100)",
        fontsize=11.6, fontweight="bold", va="top", color="#222",
    )

    rng_j = np.random.default_rng(0)
    for col, (run_id, title, words) in enumerate(VOCABS):
        axC = fig.add_subplot(gs_c[0, col])
        xs = np.array([0.0, 1.0])  # Seed 1, Seed 2
        bw = 0.32
        for s_idx, seed in enumerate(SEEDS):
            _, _, _, _, _, w_cos, b_cos, _ = results[(col, seed)]
            wm, ws = float(np.mean(w_cos)), float(np.std(w_cos))
            bm, bs = float(np.mean(b_cos)), float(np.std(b_cos))
            axC.bar(s_idx - bw / 2, wm, width=bw, yerr=ws, capsize=3.5,
                    color="#0072B2", alpha=0.88, edgecolor="#111", lw=0.7,
                    label="within same word" if (col == 0 and s_idx == 0) else None, zorder=3)
            axC.bar(s_idx + bw / 2, bm, width=bw, yerr=bs, capsize=3.5,
                    color="#BBBBBB", alpha=0.88, edgecolor="#444", lw=0.7,
                    label="between diff. words" if (col == 0 and s_idx == 0) else None, zorder=3)
            # Subtle value annotations above bars
            axC.text(s_idx - bw / 2, min(1.03, wm + ws + 0.03), f"{wm:.2f}",
                     ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#005282")
            axC.text(s_idx + bw / 2, max(0.04, bm + bs + 0.03), f"{bm:.2f}",
                     ha="center", va="bottom", fontsize=8.4, color="#444444")

        axC.axhline(0.0, color="#666666", ls=":", lw=0.9, zorder=1)
        axC.set_title(title, fontsize=10.2, fontweight="bold", pad=5)
        axC.set_xticks([0, 1])
        axC.set_xticklabels(["Seed 1", "Seed 2"], fontsize=9.8, fontweight="medium")
        axC.set_ylim(-0.18, 1.18)
        axC.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        if col == 0:
            axC.set_ylabel("trajectory cosine", fontsize=10.0, fontweight="bold")
            axC.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.4)
        axC.grid(True, axis="y", alpha=0.25, zorder=0)
        axC.spines["top"].set_visible(False)
        axC.spines["right"].set_visible(False)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
