"""Generate unified Figure 1 (v3) and full-width stacked Figure 2 (v5) for the 7-word diagnostic lexicon.

Figure 1 (v3):
  Top (A):     7-word Prefix tree (trie; 23 prefixes, left) + Minimal DFA (9 states, right) -- no other demos!
  Bottom-left (B):  Elman RNN + BPTT diagram (preserved cleanly from fig01_dfa_rnn_learning_c3_v2.jpg)
  Bottom-right (C): 7-word learning curve + before/after generation (preserved cleanly from fig01_dfa_rnn_learning_c3_v2.jpg)

Figure 2 (v5):
  Top (A, full width):    Sequential stream hidden activations + P(next)
  Bottom (B, full width): Prefix-condensed hidden activations + P(next) (23 prefixes)
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_fig2_fig3_clean as g23  # noqa: E402

SRC_FIG1 = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning_c3_v2.jpg"
OUT_FIG1 = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning_c3_v3.jpg"
OUT_FIG2 = REPO / "paper" / "figures" / "demo" / "fig02_dfa_act_prob_c3_v5.jpg"
COL_DFA = "#0072B2"
COL_TRIE = "#332288"


def render_top_row_fig1(D: dict, width_px: int, height_px: int, dpi: int = 200) -> Image.Image:
    """Render Panel A: 7-word Prefix Tree (left) + Minimal DFA (right) at exact pixel size."""
    dfa = D["dfa"]
    states = D["states"]
    state_to_color = D["state_to_color"]
    uniq_p, cond_dfa = D["uniq_p"], D["cond_dfa"]
    st_prefs = {s: [] for s in states}
    for p, s in zip(uniq_p, cond_dfa):
        st_prefs[s].append(p)
    st_prefs[dfa.dfa.start].insert(0, "ε")

    def find_st(pref):
        if pref == "ε":
            return dfa.dfa.start
        for p, s in zip(uniq_p, cond_dfa):
            if p == pref:
                return s
        return dfa.dfa.start

    accept_set = set(dfa.dfa.finals)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="white")

    fig.text(0.014, 0.965, "A", fontsize=14.5, fontweight="bold", va="top")

    # Left: Prefix Tree (Trie)
    axL = fig.add_axes([0.032, 0.04, 0.455, 0.90])
    axL.axis("off")
    axL.text(0.01, 0.98, "Prefix tree (trie; 23 prefixes, colored by minimal DFA state)",
             fontsize=9.4, fontweight="bold", color=COL_TRIE, va="top")

    trie_pos = {
        "ε":     (0.05, 0.47),
        "c":     (0.21, 0.85), "ca":  (0.41, 0.85), "cat":  (0.61, 0.85),
        "h":     (0.21, 0.71), "ha":  (0.41, 0.71), "hat":  (0.61, 0.71),
        "a":     (0.21, 0.57), "at":  (0.41, 0.57), "ate":  (0.61, 0.57),
        "p":     (0.21, 0.37), "pl":  (0.38, 0.37),
        "pla":   (0.57, 0.44), "plat":(0.76, 0.44), "plate":(0.94, 0.44),
        "plu":   (0.57, 0.30), "plum":(0.76, 0.30),
        "s":     (0.21, 0.14), "sl":  (0.38, 0.14),
        "sla":   (0.57, 0.20), "slat":(0.76, 0.20), "slate":(0.94, 0.20),
        "slu":   (0.57, 0.06), "slum":(0.76, 0.06),
    }
    trie_edges = [
        ("ε", "c"), ("c", "ca"), ("ca", "cat"),
        ("ε", "h"), ("h", "ha"), ("ha", "hat"),
        ("ε", "a"), ("a", "at"), ("at", "ate"),
        ("ε", "p"), ("p", "pl"), ("pl", "pla"), ("pla", "plat"), ("plat", "plate"),
        ("pl", "plu"), ("plu", "plum"),
        ("ε", "s"), ("s", "sl"), ("sl", "sla"), ("sla", "slat"), ("slat", "slate"),
        ("sl", "slu"), ("slu", "slum"),
    ]
    for p0, p1 in trie_edges:
        x0, y0 = trie_pos[p0]
        x1, y1 = trie_pos[p1]
        axL.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9.5,
            lw=1.1, color="#666666", shrinkA=12, shrinkB=12, zorder=2,
        ))
    word_set = set(g23.g3.WORDS)
    for p, (x, y) in trie_pos.items():
        col = state_to_color[find_st(p)]
        is_w = p in word_set
        axL.text(
            x, y, p, fontsize=8.0 if len(p) <= 3 else 7.4,
            fontweight="bold" if is_w else "medium",
            ha="center", va="center", color="#111111",
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=col, lw=2.1 if is_w else 1.5),
            zorder=4,
        )
    axL.set_xlim(-0.02, 1.02); axL.set_ylim(-0.02, 1.02)

    # Right: Minimal DFA (9 states)
    axR = fig.add_axes([0.515, 0.04, 0.465, 0.90])
    axR.axis("off")
    axR.text(0.01, 0.98, "Minimal DFA (9 states, color-matched)",
             fontsize=9.4, fontweight="bold", color=COL_DFA, va="top")

    coords = {
        find_st("ε"):   (0.06, 0.48),
        find_st("c"):   (0.28, 0.80),
        find_st("ca"):  (0.57, 0.80),
        find_st("p"):   (0.20, 0.18),
        find_st("pl"):  (0.39, 0.18),
        find_st("plu"): (0.64, 0.12),
        find_st("a"):   (0.49, 0.48),
        find_st("at"):  (0.71, 0.48),
        find_st("ate"): (0.91, 0.48),
    }
    edge_labels = {}
    for (s0, ch), s1 in dfa.dfa.delta.items():
        edge_labels.setdefault((s0, s1), []).append(ch)
    for (s0, s1), chs_e in edge_labels.items():
        if s0 not in coords or s1 not in coords:
            continue
        x0, y0 = coords[s0]
        x1, y1 = coords[s1]
        rad = -0.15 if (s0 == find_st("ca") and s1 == find_st("ate")) else (0.17 if (s0 == find_st("plu") and s1 == find_st("ate")) else 0.0)
        axR.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>", mutation_scale=11, lw=1.3, color="#444444",
            shrinkA=19, shrinkB=19, zorder=2,
        ))
        mx = 0.5 * (x0 + x1) + (0.036 if rad < 0 else (-0.024 if rad > 0 else 0.0))
        my = 0.5 * (y0 + y1) + (0.055 if abs(y1 - y0) < 0.05 else 0.032)
        axR.text(mx, my, "/".join(sorted(chs_e)), fontsize=8.4, fontweight="bold",
                 ha="center", va="center", color="#222222",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9), zorder=4)

    for s, (x, y) in coords.items():
        col = state_to_color[s]
        is_acc = s in accept_set
        lbls = [p for p in st_prefs[s] if p != "ε"] if len(st_prefs[s]) > 1 else st_prefs[s]
        if len(lbls) >= 5:
            txt = "\n".join([", ".join(lbls[:2]), ", ".join(lbls[2:5]), ", ".join(lbls[5:])])
            fs = 7.0
        elif len(lbls) >= 3:
            txt = "\n".join(lbls)
            fs = 7.6
        else:
            txt = "\n".join(lbls)
            fs = 8.4
        axR.text(
            x, y, txt, fontsize=fs, fontweight="bold" if is_acc else "medium",
            ha="center", va="center", color="#111111",
            bbox=dict(boxstyle="round,pad=0.32" if is_acc else "circle,pad=0.28",
                      fc="white", ec=col, lw=2.4 if is_acc else 2.0),
            zorder=5,
        )
    axR.set_xlim(-0.02, 1.03); axR.set_ylim(-0.04, 1.04)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_fig1(D: dict) -> None:
    base = Image.open(SRC_FIG1).convert("RGB")
    W, H = base.size
    # Bottom half (B + C) starts around y = 0.455 * H
    y_split = int(round(0.455 * H))
    bot = base.crop((0, y_split, W, H))
    top_h = int(round(0.44 * H))
    top = render_top_row_fig1(D, W, top_h, dpi=200)
    out = Image.new("RGB", (W, top.height + bot.height), "white")
    out.paste(top, (0, 0))
    out.paste(bot, (0, top.height))
    out.save(OUT_FIG1, quality=95)
    print("Saved", OUT_FIG1)


def build_fig2_stacked(D: dict) -> None:
    state_to_color = D["state_to_color"]
    uniq_p, cond_dfa = D["uniq_p"], D["cond_dfa"]
    chars = D["chars"]
    hs_seq, probs_seq, lbl_seq = D["hs_seq"], D["probs_seq"], D["lbl_seq"]
    cond_h, cond_p = D["cond_h"], D["cond_p"]
    p_order, u_order, u_order_seq = D["p_order"], D["u_order"], D["u_order_seq"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.9})
    fig = plt.figure(figsize=(12.6, 10.6), facecolor="white")

    # ---- Panel A (top, full width): Sequential stream h + P(next) ----
    fig.text(0.014, 0.975, "A", fontsize=16, fontweight="bold", va="top")
    axA1 = fig.add_axes([0.070, 0.710, 0.855, 0.235])
    axA2 = fig.add_axes([0.070, 0.555, 0.855, 0.140])
    axA1.set_title("Sequential stream activations and next-character predictions", fontsize=11.0, fontweight="bold", pad=7)
    imA1 = axA1.imshow(hs_seq[:, u_order_seq].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axA1.set_ylabel("hidden units", fontsize=10.0)
    axA1.set_xticks([]); axA1.set_yticks([0, 24, 49])
    cbA1 = fig.colorbar(imA1, cax=fig.add_axes([0.935, 0.712, 0.013, 0.230]))
    cbA1.set_label("tanh", fontsize=9.0); cbA1.ax.tick_params(labelsize=8.5)

    imA2 = axA2.imshow(probs_seq.T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    c2i = {c: i for i, c in enumerate(chars)}
    for t in range(len(lbl_seq["char"]) - 1):
        axA2.scatter([t], [c2i[lbl_seq["char"][t + 1]]], s=18, color="#FF3B30", edgecolors="white", linewidths=0.4, zorder=5)
    axA2.set_ylabel("P(next)", fontsize=10.0)
    axA2.set_yticks(np.arange(len(chars))); axA2.set_yticklabels(chars, fontsize=9.0, fontweight="bold")
    axA2.set_xticks(np.arange(len(lbl_seq["char"])))
    axA2.set_xticklabels(lbl_seq["char"], fontsize=9.5, fontweight="bold")
    for tick, st in zip(axA2.get_xticklabels(), lbl_seq["dfa"]):
        tick.set_color(state_to_color[st])
    cbA2 = fig.colorbar(imA2, cax=fig.add_axes([0.935, 0.557, 0.013, 0.136]))
    cbA2.set_label("prob", fontsize=9.0); cbA2.ax.tick_params(labelsize=8.5)

    # ---- Panel B (bottom, full width): Prefix-condensed h + P(next) ----
    ord_p = [uniq_p[i] for i in p_order]
    ord_st = [cond_dfa[i] for i in p_order]
    fig.text(0.014, 0.490, "B", fontsize=16, fontweight="bold", va="top")
    axB1 = fig.add_axes([0.070, 0.230, 0.855, 0.235])
    axB2 = fig.add_axes([0.070, 0.075, 0.855, 0.140])
    axB1.set_title("Prefix-condensed activations and predictions (23 unique prefixes)", fontsize=11.0, fontweight="bold", pad=7)
    imB1 = axB1.imshow(cond_h[p_order][:, u_order].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axB1.set_ylabel("hidden units", fontsize=10.0)
    axB1.set_xticks([]); axB1.set_yticks([0, 24, 49])
    cbB1 = fig.colorbar(imB1, cax=fig.add_axes([0.935, 0.232, 0.013, 0.230]))
    cbB1.set_label("tanh", fontsize=9.0); cbB1.ax.tick_params(labelsize=8.5)

    imB2 = axB2.imshow(cond_p[p_order].T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    axB2.set_ylabel("P(next)", fontsize=10.0)
    axB2.set_yticks(np.arange(len(chars))); axB2.set_yticklabels(chars, fontsize=9.0, fontweight="bold")
    axB2.set_xticks(np.arange(len(ord_p)))
    axB2.set_xticklabels(ord_p, rotation=38, ha="right", fontsize=9.5, fontweight="bold")
    for tk, st in zip(axB2.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    cbB2 = fig.colorbar(imB2, cax=fig.add_axes([0.935, 0.077, 0.013, 0.136]))
    cbB2.set_label("prob", fontsize=9.0); cbB2.ax.tick_params(labelsize=8.5)

    fig.savefig(OUT_FIG2, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG2)


if __name__ == "__main__":
    D = g23.compute_shared_data()
    build_fig1(D)
    build_fig2_stacked(D)
