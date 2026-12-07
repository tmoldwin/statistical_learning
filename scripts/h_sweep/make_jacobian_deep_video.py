"""Generate a thorough, 7-scene (~3.5 min) narrated 720p explainer video on
Local Jacobian Contraction & Emergent Boundary Reset in Predictive RNNs.

Synthesizes each scene's neural voiceover first (edge-tts, en-US-AndrewNeural),
then renders each scene's animation to match the exact spoken duration, and muxes
into: paper/figures/compare/jacobian_contraction_deep_explainer.mp4
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
import json
import subprocess
import sys
from pathlib import Path

import edge_tts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]
from plot_100x100_rich import EDGES, binned, load, peak_minus_final  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT_MP4 = REPO / "paper" / "figures" / "compare" / "jacobian_contraction_deep_explainer.mp4"
TMP_DIR = Path(r"C:\Users\tmold\.gemini\antigravity\brain\19a837ea-82db-4d0f-9c34-aec614fa02cf\scratch\deep_narration")

FPS = 15
W_PX, H_PX = 1280, 720
DPI = 160
FIG_W, FIG_H = W_PX / DPI, H_PX / DPI
VOICE = "en-US-AndrewNeural"
PAD_SEC = 0.8

# Dark slate 3Blue1Brown-inspired palette
BG = "#0F172A"
PANEL_BG = "#1E293B"
FG = "#F8FAFC"
MUTED = "#94A3B8"
GRID = "#334155"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
CORAL = "#FB7185"
GREEN = "#34D399"
PURPLE = "#C084FC"

SCRIPTS = [
    # Scene 1: The Puzzle
    (
        "Let's unpack one of the coolest mechanisms in our paper: Jacobian contraction at word boundaries. "
        "Start with the puzzle. We train a plain, single-layer Elman RNN to predict the next character in an "
        "unsegmented stream of words, like cat, plum, hat, with no spaces. "
        "When the network is wide, with more hidden units than minimal DFA states, traces of the previous word "
        "linger as fading echoes. But when hidden capacity gets tight, fewer units than DFA states, something "
        "surprising happens: the network actively erases the previous word, while still remembering letters "
        "inside the current word. "
        "A plain Elman RNN has no reset gate like a GRU or an LSTM. So how does it pull this off?"
    ),
    # Scene 2: Tracking a difference between two histories
    (
        "To see how, let's track what happens to the difference between two different past histories. "
        "Imagine two streams that just finished two different words: stream A ended with cat, and stream B "
        "ended with plum. Their hidden states, h A and h B, differ by some vector delta at step t minus one. "
        "Now suppose the exact same next letter, x t, arrives in both streams. "
        "Look at the Elman RNN update equation: h t equals tanh of W x h times x t, plus W h h times h t minus one, "
        "plus a bias. Because both streams receive the exact same input letter x t, the input term and the bias "
        "are identical. The only way the two hidden states can still tell cat and plum apart after step t is "
        "through the recurrent term, W h h times h t minus one."
    ),
    # Scene 3: Chain rule derivation of J_t
    (
        "Now apply a little bit of calculus—just the chain rule—to see how big that difference delta is after step t. "
        "First, multiplying the difference delta t minus one by the recurrent weight matrix W h h produces a "
        "change in each unit's pre-activation, z. "
        "Second, that pre-activation passes through the tanh nonlinearity. For a small change in z, the change "
        "in tanh of z is simply the slope of tanh at that point, which is one minus h squared, times the change in z. "
        "Put those two steps together, and the new difference delta t is approximately J t times delta t minus one, "
        "where J t is the local Jacobian: the diagonal matrix of slopes, one minus h t squared, multiplying W h h. "
        "Notice the two parts: W h h is fixed after training, but one minus h t squared changes at every single step "
        "depending on where the hidden units sit on the tanh curve."
    ),
    # Scene 4: Geometric meaning of ||J_t||_2
    (
        "So what does the single number we plot—the spectral norm, norm of J t—actually mean? "
        "Picture a unit circle containing every possible direction that a past-history difference delta t minus one "
        "could point. When you multiply every point on that circle by the matrix J t, the circle deforms into an ellipse. "
        "The spectral norm, norm of J t, is simply the length of the longest semi-axis of that ellipse: "
        "the maximum possible stretch factor in any direction. "
        "When norm of J t is greater than one, the ellipse sticks outside the circle, so past differences can survive "
        "or even grow. "
        "When norm of J t drops below one, the entire ellipse shrinks strictly inside the unit circle. "
        "That is called contraction: no matter which direction the past difference pointed, it is guaranteed to shrink "
        "toward zero."
    ),
    # Scene 5: How tanh saturation builds a homemade reset gate
    (
        "Now here is the punchline for how a plain RNN builds a homemade reset gate out of tanh. "
        "Watch what happens to a hidden layer of six units, using the exact same recurrent weight matrix W h h, "
        "at two different moments in time. "
        "When the units are unsaturated, sitting near the middle of the tanh curve, their activations h are small, "
        "so their slopes one minus h squared are close to one. Every row of W h h passes through at full strength, "
        "and the Jacobian norm stays large, around two to three. "
        "Now push those same units hard into saturation, near plus or minus one. Their slopes one minus h squared "
        "collapse toward zero, multiplying almost every row of W h h by zero and crushing the Jacobian norm below one. "
        "And notice why we need the Jacobian rather than just measuring tanh saturation alone: inside a word, "
        "average saturation also rises to zero point eight four, yet because W h h grows with DFA size, the net "
        "Jacobian norm still climbs toward three. Only at word-end does saturation hit zero point nine seven, "
        "overpowering W h h and crossing the exact contraction threshold of one."
    ),
    # Scene 6: Why tight capacity forces boundary reset (and state-space cloud)
    (
        "Why does gradient descent turn this reset gate on specifically at word endings, and only when capacity is tight? "
        "When hidden size H is larger than the number of DFA states, the network has spare dimensions orthogonal to "
        "its predictive states, so fading echoes of the previous word can linger harmlessly without hurting predictions. "
        "When H is smaller than the number of DFA states, there are no spare dimensions left. Any leftover trace of the "
        "previous word collides with the active predictive directions and adds cross-entropy error at the start of the "
        "next word. "
        "So look at what tight networks learn to do to twenty-four different past histories: on the left, inside a word, "
        "units stay unsaturated and the Jacobian norm stays near three, keeping letter histories cleanly separated. "
        "On the right, on the last letter of a word, units slam into saturation, the Jacobian drops to zero point four five, "
        "and the entire cloud implodes onto the shared boundary hub, wiping out which word just ended."
    ),
    # Scene 7: Real data across all 2,223 networks (Fig 5H + 5I)
    (
        "Finally, here is the real data across all two thousand two hundred solved networks, side by side from Figure five. "
        "On the left is Figure five H, the behavioral effect: below capacity load one, neither current-word nor "
        "previous-word letters decay after their training peak. Once DFA over H crosses one, previous-word decay "
        "shoots up to zero point six seven, while current-word letters barely decay at all. "
        "On the right is Figure five I, the dynamical mechanism we just derived. As capacity load increases, within-word "
        "and word-start Jacobians climb steadily toward three. Only the word-end boundary plunges in the opposite direction, "
        "crossing below the contraction threshold of one all the way down to zero point four five. "
        "That is how a simple recurrent network allocates tight capacity: it keeps memory open inside words, and "
        "uses tanh saturation to contract the Jacobian and reset its state at every word boundary."
    ),
]


def ease(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def probe_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(path),
    ])
    return float(json.loads(out)["format"]["duration"])


async def synth_all():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    paths, durs = [], []
    for i, text in enumerate(SCRIPTS, 1):
        p = TMP_DIR / f"deep_scene_{i}.mp3"
        if not p.exists() or p.stat().st_size == 0:
            comm = edge_tts.Communicate(text, VOICE, rate="+0%")
            await comm.save(str(p))
        dur = probe_duration(p)
        paths.append(p)
        durs.append(dur)
        print(f"Scene {i} audio: {dur:.2f}s", flush=True)
    return paths, durs


def load_real_data():
    d = load()
    jc = json.loads((RICH / "jacobian_contraction.json").read_text(encoding="utf-8"))
    runs = [r for r in d["runs"] if r["iters_to_solve"] is not None]
    ratios = np.array([r["dfa_n"] / r["H"] for r in runs], float)
    dec = {}
    for key in ("k1_out", "k1", "k1_in"):
        y = np.array([peak_minus_final(r, key) for r in runs], float)
        dec[key] = binned(ratios, y, EDGES)
    jac = {}
    for key in ("j_spec_mid", "j_spec_start", "j_spec_end"):
        y = np.array([(jc.get(r.get("_key", ""), {}) or {}).get(key, np.nan) for r in runs], float)
        jac[key] = binned(ratios, y, EDGES)
    return dec, jac


def setup_ax(ax):
    ax.set_facecolor(PANEL_BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(True, color=GRID, alpha=0.35, lw=0.7)


def draw_header(fig, step_num: str, title: str, subtitle: str):
    fig.text(0.04, 0.94, step_num, color=AMBER, fontsize=10, fontweight="bold", va="top")
    fig.text(0.155, 0.945, title, color=FG, fontsize=14, fontweight="bold", va="top")
    fig.text(0.04, 0.88, subtitle, color=MUTED, fontsize=9.6, va="top")


# ------------------------------------------------------------------ 7 Scenes

def scene1(fig, p: float):
    """The Puzzle: Why does a tight Elman RNN forget ONLY across word boundaries?"""
    draw_header(
        fig, "PART 1 / 7",
        "The Puzzle: Selective Forgetting Without a Reset Gate",
        "Plain Elman RNNs trained on unsegmented character streams erase previous words only when H < |Q_min|"
    )
    ax = fig.add_axes([0.05, 0.10, 0.90, 0.72])
    ax.set_facecolor(BG); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2)

    # Stream of letters across top
    stream = list("catplumhat")
    word_col = [CORAL]*3 + [CYAN]*4 + [GREEN]*3
    ax.text(5.0, 5.85, "Unsegmented character stream (no spaces, no boundary markers):",
            color=MUTED, fontsize=10, ha="center")
    for idx, (ch, col) in enumerate(zip(stream, word_col)):
        x = 1.4 + idx * 0.78
        alpha = ease((p - idx * 0.03) / 0.12)
        rect = FancyBboxPatch((x - 0.28, 4.95), 0.56, 0.62, boxstyle="round,pad=0.06",
                              facecolor=PANEL_BG, edgecolor=col, lw=1.6, alpha=alpha)
        ax.add_patch(rect)
        ax.text(x, 5.26, ch, color=col, fontsize=15, fontweight="bold", ha="center", va="center", alpha=alpha)
    if p > 0.25:
        a = ease((p - 0.25) / 0.15)
        ax.axvline(3.35, ymin=0.77, ymax=0.92, color=AMBER, ls="--", lw=1.8, alpha=a)
        ax.axvline(6.47, ymin=0.77, ymax=0.92, color=AMBER, ls="--", lw=1.8, alpha=a)
        ax.text(3.35, 4.72, "word boundary", color=AMBER, fontsize=8.8, ha="center", alpha=a)
        ax.text(6.47, 4.72, "word boundary", color=AMBER, fontsize=8.8, ha="center", alpha=a)

    # Two comparison boxes: Ample vs Tight
    if p > 0.35:
        a1 = ease((p - 0.35) / 0.15)
        box1 = FancyBboxPatch((0.4, 1.85), 4.25, 2.45, boxstyle="round,pad=0.14",
                              facecolor=PANEL_BG, edgecolor=CYAN, lw=1.6, alpha=a1)
        ax.add_patch(box1)
        ax.text(2.52, 3.92, "Ample capacity  (H > |Q_min|)", color=CYAN, fontsize=11.5,
                fontweight="bold", ha="center", alpha=a1)
        ax.text(2.52, 3.22, "Current word ('plum'):  REMEMBERED", color=FG, fontsize=9.8, ha="center", alpha=a1)
        ax.text(2.52, 2.68, "Previous word ('cat'):   FADING ECHO", color=GREEN, fontsize=9.8,
                fontweight="bold", ha="center", alpha=a1)
        ax.text(2.52, 2.12, "Extra dimensions carry leftover history\nharmlessly without hurting predictions.",
                color=MUTED, fontsize=8.8, ha="center", alpha=a1)

    if p > 0.55:
        a2 = ease((p - 0.55) / 0.15)
        box2 = FancyBboxPatch((5.35, 1.85), 4.25, 2.45, boxstyle="round,pad=0.14",
                              facecolor=PANEL_BG, edgecolor=AMBER, lw=1.6, alpha=a2)
        ax.add_patch(box2)
        ax.text(7.48, 3.92, "Tight capacity  (H < |Q_min|)", color=AMBER, fontsize=11.5,
                fontweight="bold", ha="center", alpha=a2)
        ax.text(7.48, 3.22, "Current word ('plum'):  REMEMBERED", color=FG, fontsize=9.8, ha="center", alpha=a2)
        ax.text(7.48, 2.68, "Previous word ('cat'):   ACTIVELY ERASED!", color=CORAL, fontsize=9.8,
                fontweight="bold", ha="center", alpha=a2)
        ax.text(7.48, 2.12, "Previous-word letters vanish across the\nboundary, while within-word letters survive.",
                color=MUTED, fontsize=8.8, ha="center", alpha=a2)

    if p > 0.78:
        a3 = ease((p - 0.78) / 0.14)
        qbox = FancyBboxPatch((1.3, 0.28), 7.4, 1.05, boxstyle="round,pad=0.12",
                              facecolor="#172554", edgecolor=AMBER, lw=1.8, alpha=a3)
        ax.add_patch(qbox)
        ax.text(5.0, 0.80, "A plain Elman RNN has NO reset gate (no GRU / LSTM).\nHow does it selectively erase history at word boundaries?",
                color=FG, fontsize=11, fontweight="bold", ha="center", va="center", alpha=a3)


def scene2(fig, p: float):
    """Tracking a difference delta_{t-1} between two histories."""
    draw_header(
        fig, "PART 2 / 7",
        "Tracking a Difference Between Two Past Histories",
        "When the exact same next letter arrives, only the recurrent weights W_hh can carry past differences forward"
    )
    ax = fig.add_axes([0.05, 0.10, 0.90, 0.73])
    ax.set_facecolor(BG); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.4)

    # Stream A vs Stream B boxes on left
    a1 = ease(p / 0.18)
    for y, lbl, hist, col in [
        (4.5, "Stream A", "...cat", CYAN),
        (2.4, "Stream B", "...plum", AMBER),
    ]:
        box = FancyBboxPatch((0.35, y - 0.55), 2.35, 1.15, boxstyle="round,pad=0.1",
                             facecolor=PANEL_BG, edgecolor=col, lw=1.6, alpha=a1)
        ax.add_patch(box)
        ax.text(1.52, y + 0.24, f"{lbl}:  '{hist}'", color=col, fontsize=11, fontweight="bold", ha="center", alpha=a1)
        ax.text(1.52, y - 0.22, r"state  $\mathbf{h}_{t-1}^{(A)}$" if lbl.endswith("A") else r"state  $\mathbf{h}_{t-1}^{(B)}$",
                color=FG, fontsize=10.5, ha="center", alpha=a1)

    # Difference bracket between A and B
    if p > 0.18:
        ad = ease((p - 0.18) / 0.15)
        ax.annotate("", xy=(1.52, 3.92), xytext=(1.52, 2.98),
                    arrowprops=dict(arrowstyle="<->", color=CORAL, lw=2.4, alpha=ad))
        ax.text(1.75, 3.45, r"$\boldsymbol{\delta}_{t-1} = \mathbf{h}_{t-1}^{(B)} - \mathbf{h}_{t-1}^{(A)}$",
                color=CORAL, fontsize=11, fontweight="bold", va="center", alpha=ad)

    # Same input letter x_t arriving
    if p > 0.36:
        ax_in = ease((p - 0.36) / 0.15)
        ibox = FancyBboxPatch((3.95, 5.15), 2.25, 0.85, boxstyle="round,pad=0.08",
                              facecolor=PANEL_BG, edgecolor=GREEN, lw=1.6, alpha=ax_in)
        ax.add_patch(ibox)
        ax.text(5.07, 5.58, r"Same input letter  $\mathbf{x}_t$", color=GREEN, fontsize=10.5,
                fontweight="bold", ha="center", va="center", alpha=ax_in)
        ax.annotate("", xy=(5.07, 4.45), xytext=(5.07, 5.12),
                    arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.0, alpha=ax_in))

    # RNN update box in middle
    if p > 0.48:
        au = ease((p - 0.48) / 0.15)
        ubox = FancyBboxPatch((3.45, 2.65), 3.35, 1.75, boxstyle="round,pad=0.12",
                              facecolor="#172554", edgecolor=CYAN, lw=1.8, alpha=au)
        ax.add_patch(ubox)
        ax.text(5.12, 3.92, "Elman RNN update", color=CYAN, fontsize=10.5, fontweight="bold", ha="center", alpha=au)
        ax.text(5.12, 3.38, r"$\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + \mathbf{b}_h + W_{hh}\mathbf{h}_{t-1})$",
                color=FG, fontsize=11.5, ha="center", va="center", alpha=au)
        ax.text(4.78, 2.90, "identical for A & B", color=GREEN, fontsize=8.5, fontweight="bold", ha="center", alpha=au)
        ax.annotate("", xy=(3.42, 4.15), xytext=(2.75, 4.45), arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.8, alpha=au))
        ax.annotate("", xy=(3.42, 2.95), xytext=(2.75, 2.55), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8, alpha=au))

    # Output states h_t^(A) and h_t^(B) on right
    if p > 0.68:
        ao = ease((p - 0.68) / 0.16)
        ax.annotate("", xy=(7.45, 4.45), xytext=(6.83, 3.95), arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.8, alpha=ao))
        ax.annotate("", xy=(7.45, 2.55), xytext=(6.83, 3.10), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8, alpha=ao))
        for y, lbl, col in [(4.5, r"$\mathbf{h}_t^{(A)}$", CYAN), (2.4, r"$\mathbf{h}_t^{(B)}$", AMBER)]:
            box = FancyBboxPatch((7.5, y - 0.45), 2.0, 0.90, boxstyle="round,pad=0.1",
                                 facecolor=PANEL_BG, edgecolor=col, lw=1.6, alpha=ao)
            ax.add_patch(box)
            ax.text(8.5, y, lbl, color=FG, fontsize=12, fontweight="bold", ha="center", va="center", alpha=ao)
        ax.annotate("", xy=(8.5, 3.98), xytext=(8.5, 2.90),
                    arrowprops=dict(arrowstyle="<->", color=CORAL, lw=2.4, alpha=ao))
        ax.text(8.7, 3.45, r"$\boldsymbol{\delta}_t$", color=CORAL, fontsize=12.5, fontweight="bold", va="center", alpha=ao)

        # Bottom takeaway
        tbox = FancyBboxPatch((1.1, 0.35), 7.8, 1.15, boxstyle="round,pad=0.12",
                              facecolor=PANEL_BG, edgecolor=CORAL, lw=1.5, alpha=ao)
        ax.add_patch(tbox)
        ax.text(5.0, 0.92, "Because x_t and b_h are identical for both streams,\nonly  W_hh h_{t-1}  can carry the difference  delta  into step t!",
                color=FG, fontsize=10.8, fontweight="bold", ha="center", va="center", alpha=ao)


def scene3(fig, p: float):
    """Step-by-step chain rule derivation of J_t = diag(1 - h_t^2) W_hh."""
    draw_header(
        fig, "PART 3 / 7",
        "Where the Local Jacobian  J_t  Comes From  (Chain Rule)",
        "Two simple steps turn a past difference delta_{t-1} into the new difference delta_t"
    )
    ax = fig.add_axes([0.05, 0.08, 0.90, 0.76])
    ax.set_facecolor(BG); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.8)

    # Step 1 box
    a1 = ease(p / 0.16)
    b1 = FancyBboxPatch((0.4, 4.95), 9.2, 1.45, boxstyle="round,pad=0.12",
                        facecolor=PANEL_BG, edgecolor=CYAN, lw=1.6, alpha=a1)
    ax.add_patch(b1)
    ax.text(0.7, 6.08, "STEP 1:  Multiply by the recurrent weights", color=CYAN, fontsize=10.5, fontweight="bold", alpha=a1)
    ax.text(5.0, 5.42, r"$\Delta \mathbf{z}_t \;=\; W_{hh}\,\boldsymbol{\delta}_{t-1}$     (change in pre-activation before $\tanh$)",
            color=FG, fontsize=12.5, ha="center", va="center", alpha=a1)

    # Step 2 box
    if p > 0.28:
        a2 = ease((p - 0.28) / 0.16)
        b2 = FancyBboxPatch((0.4, 3.10), 9.2, 1.50, boxstyle="round,pad=0.12",
                            facecolor=PANEL_BG, edgecolor=GREEN, lw=1.6, alpha=a2)
        ax.add_patch(b2)
        ax.text(0.7, 4.26, "STEP 2:  Pass through the tanh nonlinearity (first-order Taylor / chain rule)",
                color=GREEN, fontsize=10.5, fontweight="bold", alpha=a2)
        ax.text(5.0, 3.62, r"$\tanh(z_i + \Delta z_i) - \tanh(z_i) \;\approx\; (1 - h_{t,i}^2)\,\Delta z_i$     since $\frac{d}{dz}\tanh(z) = 1 - \tanh^2(z)$",
                color=FG, fontsize=11.8, ha="center", va="center", alpha=a2)

    # Combined box
    if p > 0.56:
        a3 = ease((p - 0.56) / 0.16)
        b3 = FancyBboxPatch((0.4, 0.55), 9.2, 2.15, boxstyle="round,pad=0.14",
                            facecolor="#172554", edgecolor=AMBER, lw=2.0, alpha=a3)
        ax.add_patch(b3)
        ax.text(0.7, 2.38, "COMBINE THEM:  The Local Jacobian  J_t", color=AMBER, fontsize=11, fontweight="bold", alpha=a3)
        ax.text(5.0, 1.72,
                r"$\boldsymbol{\delta}_t \;\approx\; J_t\,\boldsymbol{\delta}_{t-1}, \qquad J_t \;=\; \mathrm{diag}(1 - \mathbf{h}_t^2)\; W_{hh}$",
                color=FG, fontsize=13.5, ha="center", va="center", alpha=a3)
        ax.text(5.0, 1.22,
                "diag(1 - h_t^2): changes at every step     |     W_hh: fixed weights",
                color=CYAN, fontsize=9.8, fontweight="bold", ha="center", alpha=a3)
        ax.text(5.0, 0.85, "Row i of W_hh gets scaled by (1 - h_{t,i}^2): the slope of unit i right now.",
                color=AMBER, fontsize=10, fontweight="bold", ha="center", alpha=a3)


def scene4(fig, p: float):
    """Geometric meaning of ||J_t||_2: unit circle -> ellipse (stretch vs contraction)."""
    draw_header(
        fig, "PART 4 / 7",
        "What  ||J_t||_2  Means Geometrically  (Stretch vs. Contraction)",
        "The spectral norm ||J_t||_2 is the longest semi-axis of the deformed unit circle: the worst-case stretch"
    )
    ax1 = fig.add_axes([0.07, 0.15, 0.37, 0.62])
    ax2 = fig.add_axes([0.56, 0.15, 0.37, 0.62])
    for ax in (ax1, ax2):
        setup_ax(ax)
        ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6); ax.set_aspect("equal")
        ax.axhline(0, color=GRID, lw=0.8); ax.axvline(0, color=GRID, lw=0.8)

    theta = np.linspace(0, 2 * np.pi, 180)
    circ = np.vstack([np.cos(theta), np.sin(theta)])

    # Left: Unit circle of all directions
    ax1.set_title(r"All unit differences  $\|\boldsymbol{\delta}_{t-1}\|_2 = 1$", fontsize=10.5, pad=8)
    ax1.plot(circ[0], circ[1], color=CYAN, lw=2.2)
    ax1.fill(circ[0], circ[1], color=CYAN, alpha=0.10)
    # Show 8 radial arrows
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        ax1.annotate("", xy=(np.cos(ang), np.sin(ang)), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2, alpha=0.6))
    ax1.set_xlabel("hidden dim 1"); ax1.set_ylabel("hidden dim 2")

    # Right: First stretch (0..0.48), then contract strictly inside unit circle (0.52..0.92)
    if p < 0.48:
        s = ease(p / 0.32)
        sx = 1.0 + 1.25 * s
        sy = 1.0 - 0.25 * s
        ang = 0.42 * s
        col = CYAN
        tag = r"$\|J_t\|_2 > 1$: some directions stretch!"
    else:
        s = ease((p - 0.50) / 0.34)
        sx = 2.25 - 1.80 * s
        sy = 0.75 - 0.42 * s
        ang = 0.42 * (1.0 - 0.5 * s)
        col = AMBER if sx < 1.0 else CYAN
        tag = r"$\|J_t\|_2 < 1$: CONTRACTION — every direction shrinks!" if sx < 1.0 else r"Shrinking toward unit circle..."

    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    J = R @ np.diag([sx, sy])
    ell = J @ circ
    ax2.set_title(r"After multiplying by $J_t$:  $\boldsymbol{\delta}_t = J_t\,\boldsymbol{\delta}_{t-1}$", fontsize=10.5, pad=8)
    ax2.plot(circ[0], circ[1], color=MUTED, ls=":", lw=1.4, label="original unit circle")
    ax2.plot(ell[0], ell[1], color=col, lw=2.5)
    ax2.fill(ell[0], ell[1], color=col, alpha=0.18)

    # Highlight longest semi-axis = ||J_t||_2
    v_max = R @ np.array([sx, 0.0])
    ax2.annotate("", xy=v_max, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=CORAL, lw=2.8))
    ax2.text(v_max[0] * 0.55, v_max[1] * 0.55 + 0.25, f"||J_t||_2 = {sx:.2f}",
             color=CORAL, fontsize=10.5, fontweight="bold", ha="center")
    ax2.text(0.0, 2.22, tag, color=col, fontsize=9.3, fontweight="bold", ha="center")
    ax2.text(0.0, -2.28, r"$\|\boldsymbol{\delta}_t\|_2 \;\leq\; \|J_t\|_2 \,\|\boldsymbol{\delta}_{t-1}\|_2$",
             color=FG, fontsize=11, ha="center")
    ax2.set_xlabel("hidden dim 1")

    fig.text(0.495, 0.47, r"$J_t$", color=CYAN, fontsize=15, fontweight="bold", ha="center")
    fig.text(0.495, 0.43, r"$\longrightarrow$", color=FG, fontsize=22, ha="center")


def scene5(fig, p: float):
    """How tanh saturation creates a homemade reset gate (6-unit bar demo + tanh curve)."""
    draw_header(
        fig, "PART 5 / 7",
        "How tanh Saturation Builds a Homemade Reset Gate",
        "Same fixed W_hh, two different states: saturating hidden units multiplies rows of W_hh by ~0"
    )
    ax1 = fig.add_axes([0.07, 0.20, 0.40, 0.54])
    ax2 = fig.add_axes([0.55, 0.20, 0.40, 0.54])
    setup_ax(ax1); setup_ax(ax2)

    z = np.linspace(-4, 4, 300)
    h_curve = np.tanh(z)
    sl_curve = 1.0 - h_curve ** 2

    # Sweep 6 representative hidden units from unsaturated (|z|~0.2..0.7) to saturated (|z|~2.0..3.0)
    s = ease((p - 0.12) / 0.68)
    z_unsat = np.array([-0.55, -0.20, 0.15, 0.35, -0.40, 0.60])
    z_sat   = np.array([-2.55, -2.10, 2.40, 2.75, -2.25, 2.90])
    z_cur = (1.0 - s) * z_unsat + s * z_sat
    h_cur = np.tanh(z_cur)
    g_cur = 1.0 - h_cur ** 2
    mean_g = float(g_cur.mean())
    est_norm = 3.0 * mean_g
    col = CYAN if est_norm >= 1.0 else AMBER

    # Left: tanh curve + derivative with the 6 units moving along it
    ax1.plot(z, h_curve, color=CYAN, lw=2.2, label=r"$h = \tanh(z)$")
    ax1.plot(z, sl_curve, color=GREEN, lw=2.0, ls="--", label=r"slope  $1 - h^2$")
    ax1.scatter(z_cur, h_cur, color=AMBER, s=60, zorder=6)
    ax1.scatter(z_cur, g_cur, color=CORAL, s=50, zorder=6)
    ax1.set_xlim(-4, 4); ax1.set_ylim(-1.2, 1.25)
    ax1.set_xlabel("pre-activation  z"); ax1.set_ylabel("activation / slope")
    ax1.set_title("6 hidden units sliding into saturation", fontsize=10.5, pad=8)
    ax1.legend(frameon=False, labelcolor=FG, loc="lower right", fontsize=8.8)

    # Right: Bar chart of each unit's effective recurrent gate (1 - h_i^2)
    idx = np.arange(1, 7)
    ax2.bar(idx, g_cur, color=col, width=0.58, alpha=0.88, edgecolor=FG, lw=0.7)
    ax2.axhline(1.0, color=GRID, ls="--", lw=1.0)
    ax2.set_ylim(0, 1.18); ax2.set_xticks(idx); ax2.set_xticklabels([f"u{i}" for i in idx])
    ax2.set_xlabel("hidden unit"); ax2.set_ylabel(r"row multiplier on $W_{hh}$:  $1 - h_i^2$")
    ax2.set_title("Effective recurrent gate per unit", fontsize=10.5, pad=8)
    for x, g in zip(idx, g_cur):
        ax2.text(x, g + 0.03, f"{g:.2f}", color=FG, fontsize=8.5, ha="center")

    status = "UNSATURATED: gates OPEN  (memory passes through)" if est_norm >= 1.0 else "SATURATED: gates CLOSED!  (W_hh crushed -> reset!)"
    ax2.text(3.5, 1.06, status, color=col, fontsize=9.2, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=col, lw=1.1))

    fig.text(
        0.50, 0.055,
        f"Mean gate (1 - h^2) = {mean_g:.2f}    |    Resulting Jacobian norm  ||J_t||_2  ~  {est_norm:.2f}",
        color=col, fontsize=11, fontweight="bold", ha="center",
    )


def scene6(fig, p: float):
    """Why tight capacity forces boundary reset + 24-history cloud imploding."""
    draw_header(
        fig, "PART 6 / 7",
        "Why Tight Capacity Forces a Word-End Reset",
        "When H < |Q_min|, no spare dimensions exist — so SGD collapses previous-word histories at the boundary hub"
    )
    # Top conceptual banner
    fig.text(
        0.50, 0.79,
        "Ample (H > |Q_min|): spare dimensions hold fading echoes harmlessly     |     "
        "Tight (H < |Q_min|): carryover collides with predictions -> SGD must crush it!",
        color=FG, fontsize=9.4, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PANEL_BG, edgecolor=AMBER, lw=1.1),
    )

    ax1 = fig.add_axes([0.07, 0.12, 0.39, 0.58])
    ax2 = fig.add_axes([0.54, 0.12, 0.39, 0.58])

    rng = np.random.default_rng(7)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rad = 0.65 + 0.35 * rng.uniform(-1, 1, size=24)
    pts0 = np.vstack([rad * np.cos(ang), rad * np.sin(ang)])
    colors = plt.cm.hsv(np.linspace(0, 0.92, 24))

    # Animate after initial explanation (0.25..0.90)
    if p < 0.25:
        s1 = s2 = 0.0
    elif p < 0.58:
        s1 = ease((p - 0.25) / 0.28); s2 = 0.0
    else:
        s1 = 1.0; s2 = ease((p - 0.60) / 0.28)

    R1 = np.array([[np.cos(0.45 * s1), -np.sin(0.45 * s1)], [np.sin(0.45 * s1), np.cos(0.45 * s1)]])
    pts_mid = R1 @ (pts0 * (1.0 + 0.40 * s1 + 0.25 * s2))
    pts_end = pts0 * ((1.0 - 0.55 * s1) * (1.0 - 0.55 * s2))

    for ax, pts, title, col, note in [
        (ax1, pts_mid, r"Within-word step  ($\|J_t\|_2 \approx 2.9$)", CYAN,
         "Unsaturated -> histories stay distinct\n(current-word letters preserved)"),
        (ax2, pts_end, r"Word-end boundary  ($\|J_t\|_2 \approx 0.45$)", AMBER,
         "Saturated -> cloud collapses to hub\n(previous word actively erased!)"),
    ]:
        setup_ax(ax)
        ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal")
        ax.axhline(0, color=GRID, lw=0.8); ax.axvline(0, color=GRID, lw=0.8)
        ax.scatter(pts0[0], pts0[1], c=colors, s=18, alpha=0.20)
        for i in range(24):
            ax.plot([pts0[0, i], pts[0, i]], [pts0[1, i], pts[1, i]], color=colors[i], lw=0.9, alpha=0.45)
        ax.scatter(pts[0], pts[1], c=colors, s=55, edgecolors=BG, linewidths=0.6, zorder=5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=col, pad=8)
        spread = float(np.sqrt(np.mean(np.sum(pts ** 2, axis=0))))
        ax.text(0.0, -1.98, f"cloud radius = {spread:.2f}", color=col, fontsize=10, fontweight="bold", ha="center")
        ax.text(0.0, 1.92, note, color=FG, fontsize=8.6, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=col, lw=1.0, alpha=0.9))
        ax.set_xlabel("hidden dim 1")
    ax1.set_ylabel("hidden dim 2")


def scene7(fig, p: float, dec: dict, jac: dict):
    """Real data across all 2,223 solved RNNs: Fig 5H (forgetting) + Fig 5I (Jacobian)."""
    draw_header(
        fig, "PART 7 / 7",
        "Real Data Across All 2,223 Trained RNNs  (Figures 5H & 5I)",
        "The behavioral erasure on the left is driven directly by the boundary Jacobian contraction on the right"
    )
    ax1 = fig.add_axes([0.08, 0.16, 0.39, 0.62])
    ax2 = fig.add_axes([0.56, 0.16, 0.39, 0.62])

    ticks = [0.1, 0.25, 0.5, 1, 2, 5]
    for ax in (ax1, ax2):
        setup_ax(ax)
        ax.set_xscale("log")
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlim(0.07, 6.5)
        ax.axvline(1.0, color=CORAL, ls="--", lw=1.6, alpha=0.9)
        ax.set_xlabel("capacity load   DFA / H")

    # Left: Fig 5H progressive reveal (0..0.48)
    p_left = ease(p / 0.45)
    for key, col, lbl in [
        ("k1_out", CORAL, "previous word (1-back)"),
        ("k1",     MUTED, "all letters (1-back)"),
        ("k1_in",  CYAN,  "current word (1-back)"),
    ]:
        x, m, se = dec[key]
        k = max(1, int(round(p_left * len(x))))
        if p_left > 0.01:
            ax1.errorbar(x[:k], m[:k], se[:k], fmt="-o", color=col, ms=4.5, lw=2.3, capsize=2, label=lbl)
    ax1.set_ylim(-0.02, 0.74)
    ax1.set_ylabel("post-peak decay (peak − final)")
    ax1.set_title("Fig 5H: Active forgetting is cross-boundary", fontsize=10.5, fontweight="bold", pad=8)
    if p_left > 0.02:
        ax1.legend(frameon=False, labelcolor=FG, loc="upper left", fontsize=8.8)

    # Right: Fig 5I progressive reveal (0.42..0.88)
    ax2.axhline(1.0, color=MUTED, ls=":", lw=1.4)
    ax2.axhspan(0.25, 1.0, color=AMBER, alpha=0.09)
    ax2.text(0.08, 0.86, "CONTRACTION  (||J_t||_2 < 1)", color=AMBER, fontsize=8.2, fontweight="bold")
    p_r1 = ease((p - 0.38) / 0.30)
    p_r2 = ease((p - 0.55) / 0.30)
    for key, col, lbl, pr in [
        ("j_spec_mid",   CYAN,  "within-word (rises -> 2.9)", p_r1),
        ("j_spec_start", CORAL, "word-start  (rises -> 3.1)", p_r1),
        ("j_spec_end",   AMBER, "word-end    (drops -> 0.45)", p_r2),
    ]:
        x, m, se = jac[key]
        k = max(1, int(round(pr * len(x))))
        if pr > 0.01:
            ax2.errorbar(x[:k], m[:k], se[:k], fmt="-o", color=col, ms=4.5, lw=2.3, capsize=2, label=lbl)
    ax2.set_ylim(0.25, 3.45)
    ax2.set_ylabel(r"local Jacobian norm  $\|J_t\|_2$")
    ax2.set_title("Fig 5I: Boundary reset via Jacobian contraction", fontsize=10.5, fontweight="bold", pad=8)
    if p_r1 > 0.02:
        ax2.legend(frameon=False, labelcolor=FG, loc="upper left", fontsize=8.6)

    if p > 0.82:
        a = ease((p - 0.82) / 0.12)
        ax2.annotate(
            "Emergent reset gate\n||J_t||_2 = 0.45",
            xy=(4.85, 0.46), xytext=(1.15, 0.46),
            color=AMBER, fontsize=9, fontweight="bold", alpha=a,
            arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8, alpha=a),
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=AMBER, lw=1.1, alpha=a),
        )


def render_scene_worker(args):
    s_idx, n_f, f_start, total_frames, dec, jac = args
    out_seg = TMP_DIR / f"seg_{s_idx}.mp4"
    if out_seg.exists() and out_seg.stat().st_size > 10000:
        return s_idx, str(out_seg)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W_PX}x{H_PX}", "-pix_fmt", "rgba",
        "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
        str(out_seg),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)
    try:
        for k in range(n_f):
            fig.clf()
            fig.patch.set_facecolor(BG)
            p = k / max(1, n_f - 1)
            if s_idx == 1:
                scene1(fig, p)
            elif s_idx == 2:
                scene2(fig, p)
            elif s_idx == 3:
                scene3(fig, p)
            elif s_idx == 4:
                scene4(fig, p)
            elif s_idx == 5:
                scene5(fig, p)
            elif s_idx == 6:
                scene6(fig, p)
            else:
                scene7(fig, p, dec, jac)

            prog_ax = fig.add_axes([0.0, 0.0, 1.0, 0.008])
            prog_ax.set_facecolor(PANEL_BG); prog_ax.axis("off")
            prog_ax.barh([0], [(f_start + k) / max(1, total_frames - 1)], color=AMBER, height=1.0)
            prog_ax.set_xlim(0, 1); prog_ax.set_ylim(-0.5, 0.5)

            fig.canvas.draw()
            proc.stdin.write(fig.canvas.buffer_rgba())
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace")
        ret = proc.wait()
        plt.close(fig)
        if ret != 0:
            raise RuntimeError(f"ffmpeg scene {s_idx} failed ({ret}):\n{err}")
    return s_idx, str(out_seg)


def main():
    print("1) Checking/synthesizing 7 neural voiceover tracks...", flush=True)
    audio_paths, audio_durs = asyncio.run(synth_all())

    scene_durs = [dur + PAD_SEC for dur in audio_durs]
    audio_full = TMP_DIR / "deep_audio_full.m4a"
    if not audio_full.exists() or audio_full.stat().st_size == 0:
        print("2) Concatenating audio track...", flush=True)
        inputs, af, al = [], [], []
        for i, (ap, td) in enumerate(zip(audio_paths, scene_durs)):
            inputs += ["-i", str(ap)]
            af.append(f"[{i}:a]aresample=44100,apad=pad_dur={PAD_SEC:.3f},atrim=0:{td:.3f},asetpts=PTS-STARTPTS[a{i}]")
            al.append(f"[a{i}]")
        fc = ";".join(af) + f";{''.join(al)}concat=n={len(audio_paths)}:v=0:a=1[aout]"
        subprocess.run([
            "ffmpeg", "-y", *inputs, "-filter_complex", fc, "-map", "[aout]",
            "-c:a", "aac", "-b:a", "160k", str(audio_full),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    else:
        print("2) Reusing cached audio track", flush=True)

    print("3) Loading real 2,223-run data...", flush=True)
    dec, jac = load_real_data()

    frame_counts = [int(round(td * FPS)) for td in scene_durs]
    total_frames = sum(frame_counts)
    starts = [0] + list(np.cumsum(frame_counts)[:-1])
    jobs = [(i + 1, frame_counts[i], int(starts[i]), total_frames, dec if i == 6 else None, jac if i == 6 else None)
            for i in range(7)]

    print(f"4) Rendering {total_frames} frames ({sum(scene_durs):.1f}s @ {FPS}fps) in parallel across 7 workers...", flush=True)
    segs = {}
    with ProcessPoolExecutor(max_workers=7) as ex:
        for s_idx, seg_path in ex.map(render_scene_worker, jobs):
            segs[s_idx] = seg_path
            print(f"  finished scene {s_idx}/7", flush=True)

    concat_list = TMP_DIR / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{segs[i]}'" for i in range(1, 8)), encoding="utf-8")
    print(f"5) Concatenating + muxing audio -> {OUT_MP4}...", flush=True)
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-i", str(audio_full),
        "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        str(OUT_MP4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"Saved {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
