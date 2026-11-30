"""Patch Figure 1C with high-visibility curves AND an 8-word generated probability bar chart.

Renders:
1. Top of Panel C: Learning curve (faded background train CE, bold emerald val CE,
   bold dashed orange % chars outside vocab).
2. Middle of Panel C: Compacted 'Generation before vs after learning' snippet (preserved from original).
3. Bottom of Panel C: Generated word probability distribution across all 8 words vs uniform 1/8 (12.5%),
   annotated with normalized word entropy H / log2(8) = 0.975 (validating no mode collapse).
"""

from __future__ import annotations

import io
import subprocess
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(r"c:\Code\statistical_learning")
SRC_IMG = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning.jpg"
OUT_IMG = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning_v3.jpg"


def load_demo_npz():
    raw = subprocess.check_output(
        ["git", "show", "26dbc514:experiments/eight_word_ate_at_demo_ns/rnn/model_seed1.npz"],
        cwd=REPO,
    )
    return np.load(io.BytesIO(raw), allow_pickle=True)


def measure_word_probs(npz, n_chars=40000, burn=200, seed=123):
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    Why = npz["weights_hidden_to_output"]
    bh = npz["bias_hidden"].reshape(-1)
    by = npz["bias_output"].reshape(-1)
    chars = [str(c) for c in npz["chars"]]
    words = [str(w) for w in npz["vocab_words"]]
    V, H = Wxh.shape[1], Whh.shape[0]
    rng = np.random.default_rng(seed)
    h = np.zeros(H, dtype=float)
    idx = int(rng.integers(0, V))
    out_chars = []
    for t in range(n_chars + burn):
        h = np.tanh(Wxh[:, idx] + Whh @ h + bh)
        logits = Why @ h + by
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        idx = int(rng.choice(V, p=p))
        if t >= burn:
            out_chars.append(chars[idx])
    stream = "".join(out_chars)

    sorted_words = sorted(words, key=len, reverse=True)
    counts = Counter()
    i = 0
    while i < len(stream):
        matched = None
        for w in sorted_words:
            if stream.startswith(w, i):
                matched = w
                break
        if matched is not None:
            counts[matched] += 1
            i += len(matched)
        else:
            i += 1
    total = sum(counts.values())
    probs = np.array([counts[w] / total for w in words], dtype=float)
    nz = probs[probs > 0]
    h_bits = -float(np.sum(nz * np.log2(nz)))
    h_norm = h_bits / np.log2(len(words))
    return words, probs, h_norm


def main():
    npz = load_demo_npz()
    loss_it = np.asarray(npz["loss_iterations"], dtype=float)
    seq_len = float(npz["sequence_length"]) if "sequence_length" in npz else 25.0
    loss_win = np.asarray(npz["loss_window"], dtype=float)
    if np.nanmedian(loss_win[-50:]) > 3.0:
        loss_win = loss_win / seq_len
    m_it = np.asarray(npz["metric_iterations"], dtype=float)
    m_val = np.asarray(npz["metric_val_ce"], dtype=float)
    m_oov = 100.0 * np.asarray(npz["metric_word_error_frac"], dtype=float)

    words, probs, h_norm = measure_word_probs(npz)
    print(f"8-word uniformity: H_norm = {h_norm:.4f}, probs = {dict(zip(words, np.round(100*probs, 1)))}")

    base = Image.open(SRC_IMG).convert("RGB")
    W, H = base.size
    arr = np.asarray(base)

    # Extract the exact 'Generation before vs after learning' snippet block from base image
    # Scan for non-white bounds in x=1200..1950, y=1460..1830
    sub = arr[1460:1835, 1200:1960]
    non_white_rows = np.where(sub.min(axis=(1, 2)) < 245)[0]
    gen_y0 = 1460 + int(non_white_rows[0]) - 4
    gen_y1 = 1460 + int(non_white_rows[-1]) + 4
    gen_crop = base.crop((1190, gen_y0, 1965, gen_y1))
    # Slightly compact vertically (82% scale) so both snippet and bar chart fit comfortably
    scale = 0.78
    gen_resized = gen_crop.resize(
        (int(gen_crop.width * scale), int(gen_crop.height * scale)), Image.LANCZOS
    )

    x0, x1 = 1160, 1975
    pw = x1 - x0
    dpi = 200

    # --- 1. Learning curve plot (y=858 .. 1318, height=460px) ---
    lc_y0, lc_y1 = 858, 1318
    lc_h = lc_y1 - lc_y0
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "axes.labelsize": 9.3,
        "axes.titlesize": 10.0,
    })

    fig = plt.figure(figsize=(pw / dpi, lc_h / dpi), dpi=dpi, facecolor="white")
    ax1 = fig.add_axes([0.145, 0.165, 0.705, 0.735])

    l_tr, = ax1.plot(
        loss_it, loss_win,
        color="#4B84B4", lw=0.95, alpha=0.35, zorder=2,
        label="train cross-entropy / char",
    )
    ax1.plot(m_it, m_val, color="white", lw=4.5, alpha=0.88, zorder=4)
    l_val, = ax1.plot(
        m_it, m_val,
        color="#008C5A", lw=2.5, zorder=5,
        label="val cross-entropy / char",
    )
    ax1.set_title("Training: cross-entropy vs word-validity rollout", pad=5)
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("cross-entropy / char")
    ax1.set_xlim(0, float(loss_it[-1]) + 10)
    ax1.set_ylim(0.15, 3.75)
    ax1.grid(True, alpha=0.25, zorder=0)

    ax2 = ax1.twinx()
    ax2.plot(m_it, m_oov, color="white", lw=4.0, alpha=0.82, zorder=5)
    l_oov, = ax2.plot(
        m_it, m_oov,
        color="#E66100", lw=2.3, ls="--", marker="o", markersize=3.3,
        markerfacecolor="#E66100", markeredgecolor="white", markeredgewidth=0.5,
        zorder=6,
        label="% chars outside vocab (avg)",
    )
    ax2.set_ylabel("% chars outside vocab (avg)")
    ax2.set_ylim(-1.0, 102.0)
    ax2.tick_params(axis="y", labelsize=8.6)

    handles = [l_tr, l_val, l_oov]
    leg = ax2.legend(
        handles, [h.get_label() for h in handles],
        loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC",
        framealpha=0.95, fontsize=8.3, handlelength=2.1,
    )
    leg.legend_handles[0].set_alpha(0.75)
    leg.legend_handles[0].set_linewidth(1.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    lc_img = Image.open(buf).convert("RGB").resize((pw, lc_h), Image.LANCZOS)

    # --- 2. Generated word distribution bar chart (y=1598 .. 1832, height=234px) ---
    bar_y0, bar_y1 = 1598, 1832
    bar_h = bar_y1 - bar_y0
    fig2 = plt.figure(figsize=(pw / dpi, bar_h / dpi), dpi=dpi, facecolor="white")
    axb = fig2.add_axes([0.145, 0.215, 0.785, 0.625])
    xs = np.arange(len(words))
    axb.bar(xs, 100.0 * probs, width=0.62, color="#3B7EA1", edgecolor="#1E4B63", linewidth=0.7, zorder=3)
    axb.axhline(100.0 / len(words), color="#D55E00", ls="--", lw=1.4, zorder=4, label="uniform (12.5%)")
    axb.set_xticks(xs)
    axb.set_xticklabels(words, fontsize=8.6)
    axb.set_ylabel("gen. %", fontsize=8.8)
    axb.set_ylim(0, 22.5)
    axb.set_yticks([0, 10, 20])
    axb.tick_params(axis="y", labelsize=8.3)
    axb.grid(True, axis="y", alpha=0.25, zorder=0)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    axb.set_title(
        f"Generated word distribution  ($H / \\log_2 8$ = {h_norm:.2f})",
        fontsize=9.1, pad=4,
    )
    axb.legend(loc="upper right", frameon=False, fontsize=8.0)

    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png", dpi=dpi, facecolor="white")
    plt.close(fig2)
    buf2.seek(0)
    bar_img = Image.open(buf2).convert("RGB").resize((pw, bar_h), Image.LANCZOS)

    # Composite cleanly onto white Panel C area
    out = base.copy()
    white_box = Image.new("RGB", (pw + 15, H - lc_y0), (255, 255, 255))
    out.paste(white_box, (x0, lc_y0))
    out.paste(lc_img, (x0, lc_y0))
    # Place compacted before/after snippet centered between lc and bar chart
    gen_y = lc_y1 + 12
    out.paste(gen_resized, (x0 + 62, gen_y))
    out.paste(bar_img, (x0, bar_y0))

    out.save(OUT_IMG, quality=95)
    print(f"Saved {OUT_IMG} ({OUT_IMG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
