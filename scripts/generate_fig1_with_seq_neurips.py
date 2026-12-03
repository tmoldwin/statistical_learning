"""Generate NeurIPS Figure 1 (A: Trie + Minimal DFA, B: RNN + BPTT, C: Learning curve,
D: Sequential stream activations + P(next)) with large, readable labels.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import generate_fig2_fig3_clean as g23  # noqa: E402
from generate_fig1_fig2_unified import OUT_FIG1 as SRC_FIG1_V3  # noqa: E402

OUT_FIG1_NEURIPS = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_seq_neurips.jpg"


def render_panel_d(D: dict, width_px: int, height_px: int, dpi: int = 200) -> Image.Image:
    state_to_color = D["state_to_color"]
    chars = D["chars"]
    hs_seq, probs_seq, lbl_seq = D["hs_seq"], D["probs_seq"], D["lbl_seq"]
    u_order_seq = D["u_order_seq"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.0})
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="white")

    fig.text(0.014, 0.965, "D", fontsize=16.5, fontweight="bold", va="top")

    ax1 = fig.add_axes([0.072, 0.495, 0.845, 0.405])
    ax2 = fig.add_axes([0.072, 0.115, 0.845, 0.345])

    ax1.set_title("Sequential stream activations and next-character predictions (trained RNN)",
                  fontsize=11.8, fontweight="bold", pad=8)
    im1 = ax1.imshow(hs_seq[:, u_order_seq].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax1.set_ylabel("hidden units", fontsize=11.0)
    ax1.set_xticks([])
    ax1.set_yticks([0, 24, 49])
    ax1.tick_params(axis="y", labelsize=9.8)
    cb1 = fig.colorbar(im1, cax=fig.add_axes([0.927, 0.498, 0.014, 0.398]))
    cb1.set_label("tanh", fontsize=9.8)
    cb1.set_ticks([-1, 0, 1])
    cb1.ax.tick_params(labelsize=9.0)

    im2 = ax2.imshow(probs_seq.T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    c2i = {c: i for i, c in enumerate(chars)}
    for t in range(len(lbl_seq["char"]) - 1):
        ax2.scatter([t], [c2i[lbl_seq["char"][t + 1]]], s=22, color="#FF3B30", edgecolors="white", linewidths=0.45, zorder=5)
    ax2.set_ylabel("P(next)", fontsize=11.0)
    ax2.set_yticks(np.arange(len(chars)))
    ax2.set_yticklabels(chars, fontsize=9.0, fontweight="bold")
    ax2.set_xticks(np.arange(len(lbl_seq["char"])))
    ax2.set_xticklabels(lbl_seq["char"], fontsize=11.0, fontweight="bold")
    for tick, st in zip(ax2.get_xticklabels(), lbl_seq["dfa"]):
        tick.set_color(state_to_color[st])
    cb2 = fig.colorbar(im2, cax=fig.add_axes([0.927, 0.118, 0.014, 0.338]))
    cb2.set_label("prob", fontsize=9.8)
    cb2.set_ticks([0, 0.5, 1])
    cb2.ax.tick_params(labelsize=9.0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> None:
    D = g23.compute_shared_data()
    top = Image.open(SRC_FIG1_V3).convert("RGB")
    W, H = top.size
    panel_d_h = int(round(0.41 * H))
    panel_d = render_panel_d(D, W, panel_d_h, dpi=200)

    gap = int(round(0.015 * H))
    out = Image.new("RGB", (W, H + gap + panel_d.height), "white")
    out.paste(top, (0, 0))
    out.paste(panel_d, (0, H + gap))
    out.save(OUT_FIG1_NEURIPS, quality=95)
    print(f"Saved {OUT_FIG1_NEURIPS} ({out.size})")


if __name__ == "__main__":
    main()
