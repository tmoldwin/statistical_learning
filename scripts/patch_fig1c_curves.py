"""Patch Figure 1C with much clearer visibility for val CE and % chars outside vocab curves.

Loads the exact eight_word_ate_at_demo_ns seed 1 checkpoint from git commit 26dbc514,
renders the Panel C learning curve with faded background train CE and bold high-contrast
val CE (emerald green) + % chars outside vocab (vibrant dashed orange with markers),
and composites it cleanly into paper/figures/demo/fig01_dfa_rnn_learning_v2.jpg.
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(r"c:\Code\statistical_learning")
SRC_IMG = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning.jpg"
OUT_IMG = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning_v2.jpg"


def load_demo_npz():
    raw = subprocess.check_output(
        ["git", "show", "26dbc514:experiments/eight_word_ate_at_demo_ns/rnn/model_seed1.npz"],
        cwd=REPO,
    )
    return np.load(io.BytesIO(raw), allow_pickle=True)


def main():
    npz = load_demo_npz()
    loss_it = np.asarray(npz["loss_iterations"], dtype=float)
    seq_len = float(npz["sequence_length"]) if "sequence_length" in npz else 25.0
    loss_win = np.asarray(npz["loss_window"], dtype=float)
    # Normalize loss_window to per-char if stored as sequence sum
    if np.nanmedian(loss_win[-50:]) > 3.0:
        loss_win = loss_win / seq_len
    m_it = np.asarray(npz["metric_iterations"], dtype=float)
    m_val = np.asarray(npz["metric_val_ce"], dtype=float)
    m_oov = 100.0 * np.asarray(npz["metric_word_error_frac"], dtype=float)
    print(f"Loaded checkpoint: loss_it=[{loss_it[0]:.0f}..{loss_it[-1]:.0f}] (tail median={np.nanmedian(loss_win[-50:]):.2f}), m_it=[{m_it[0]:.0f}..{m_it[-1]:.0f}] ({len(m_it)} pts)")

    base = Image.open(SRC_IMG).convert("RGB")
    W, H = base.size
    print(f"Base Fig 1 size: {W} x {H}")

    # Inspect exact bounding box of Panel C plot region in base image:
    # Panel C label is around x=1100..1150, y=855..900; chart occupies roughly x=1160..1970, y=855..1470.
    arr = np.asarray(base)
    # Find the top of "Generation before vs after learning" text below the chart
    # Scan rows y=1400..1530 in x=1200..1850 for a clean white band separating chart from text
    white_rows = []
    for y in range(1400, 1520):
        row_min = arr[y, 1200:1900].min()
        if row_min > 248:
            white_rows.append(y)
    cut_y = int(np.median(white_rows)) if white_rows else 1465
    print(f"Detected white band below Panel C chart at y={cut_y} (band {min(white_rows)}..{max(white_rows)})")

    # Box to replace: x0=1160 .. x1=1975, y0=858 .. y1=cut_y
    x0, x1 = 1160, 1975
    y0, y1 = 858, cut_y
    pw, ph = x1 - x0, y1 - y0
    dpi = 200

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.labelsize": 9.6,
        "axes.titlesize": 10.2,
    })

    fig = plt.figure(figsize=(pw / dpi, ph / dpi), dpi=dpi, facecolor="white")
    ax1 = fig.add_axes([0.145, 0.145, 0.705, 0.765])

    # 1. Faded background noisy train cross-entropy
    l_tr, = ax1.plot(
        loss_it, loss_win,
        color="#4B84B4", lw=0.95, alpha=0.35, zorder=2,
        label="train cross-entropy / char",
    )
    # 2. Bold, crisp validation cross-entropy (with subtle white halo for instant readability)
    ax1.plot(m_it, m_val, color="white", lw=4.6, alpha=0.88, zorder=4)
    l_val, = ax1.plot(
        m_it, m_val,
        color="#008C5A", lw=2.6, zorder=5,
        label="val cross-entropy / char",
    )

    ax1.set_title("Training: cross-entropy vs word-validity rollout", pad=6)
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("cross-entropy / char")
    ax1.set_xlim(0, float(loss_it[-1]) + 10)
    ax1.set_ylim(0.15, 3.75)
    ax1.grid(True, alpha=0.25, zorder=0)

    # 3. Bold, vibrant dashed orange % chars outside vocab on right axis
    ax2 = ax1.twinx()
    ax2.plot(m_it, m_oov, color="white", lw=4.2, alpha=0.82, zorder=5)
    l_oov, = ax2.plot(
        m_it, m_oov,
        color="#E66100", lw=2.4, ls="--", marker="o", markersize=3.5,
        markerfacecolor="#E66100", markeredgecolor="white", markeredgewidth=0.5,
        zorder=6,
        label="% chars outside vocab (avg)",
    )
    ax2.set_ylabel("% chars outside vocab (avg)")
    ax2.set_ylim(-1.0, 102.0)
    ax2.tick_params(axis="y", labelsize=8.8)

    # Combined legend in upper right
    handles = [l_tr, l_val, l_oov]
    labels = [h.get_label() for h in handles]
    leg = ax2.legend(
        handles, labels,
        loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC",
        framealpha=0.95, fontsize=8.6, handlelength=2.2,
    )
    # Make train legend line slightly more visible than background alpha
    leg.legend_handles[0].set_alpha(0.75)
    leg.legend_handles[0].set_linewidth(1.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    panel_img = Image.open(buf).convert("RGB").resize((pw, ph), Image.LANCZOS)

    out = base.copy()
    out.paste(panel_img, (x0, y0))
    out.save(OUT_IMG, quality=95)
    print(f"Saved {OUT_IMG} ({OUT_IMG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
