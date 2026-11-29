"""Generate Fig 8 & Fig 10 for next-letter (rnn) vs word-prediction (rnn_word)
on the poster demo vocabulary (eight_word_ate_at_demo_ns) and compose a
side-by-side summary comparison figure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visualize import write_paper_figure_dfa_geometry_and_separation
from viz.single_task_decoding import run_word_decoding_analysis


def run_for_objective(task: str, seed: int, out_root: Path, model_type: str) -> tuple[Path, Path, dict]:
    sub = out_root / model_type
    sub.mkdir(parents=True, exist_ok=True)

    fig8_path = sub / "fig8_dfa_pca_geometry_and_separation.png"
    write_paper_figure_dfa_geometry_and_separation(
        fig8_path,
        separation_task=task,
        geometry_task=task,
        model_type=model_type,
        geometry_seed=seed,
        separation_seeds=(seed,),
    )

    bundle = run_word_decoding_analysis(
        task,
        sub,
        seeds=(seed,),
        model_type=model_type,
    )
    fig10_path = sub / "decoding_with_word_seed_mean.png"
    if not fig10_path.is_file():
        matches = list(sub.rglob("decoding_with_word_seed_mean.png"))
        if matches:
            fig10_path = matches[0]
    return fig8_path, fig10_path, bundle


def summarize_decoding(bundle: dict) -> dict[str, dict[str, float]]:
    panel = bundle["panels"][str(SEED)]
    pca_curves = panel.get("pca") or {}
    out = {}
    for feat, info in pca_curves.items():
        if not info:
            continue
        chance = float(info.get("chance", 0.0))
        full = float(info.get("full_hidden", float("nan")))
        by_k = info.get("by_k") or {}
        k5 = by_k.get("5", by_k.get(5, float("nan")))
        corr = lambda v: (v - chance) / (1.0 - chance) if (1.0 - chance) > 0 else float("nan")
        out[feat] = {
            "full_corr": round(corr(full), 3),
            "pc5_corr": round(corr(float(k5)), 3),
        }
    return out


def compose_summary(
    task: str,
    seed: int,
    rnn_fig8: Path,
    rnn_fig10: Path,
    word_fig8: Path,
    word_fig10: Path,
    save_path: Path,
) -> None:
    imgs = [
        (mpimg.imread(rnn_fig8), "Next-letter objective (rnn) — Fig 8: DFA geometry & separation"),
        (mpimg.imread(rnn_fig10), "Next-letter objective (rnn) — Fig 10: Linear decoding & unit SI"),
        (mpimg.imread(word_fig8), "Word-prediction objective (rnn_word) — Fig 8: DFA geometry & separation"),
        (mpimg.imread(word_fig10), "Word-prediction objective (rnn_word) — Fig 10: Linear decoding & unit SI"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(26, 13), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"{task} (seed {seed}): Next-letter vs Word-prediction representation geometry",
        fontsize=18,
        fontweight="bold",
        y=0.985,
    )

    for ax, (im, title) in zip(axes.flat, imgs):
        ax.imshow(im)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        ax.axis("off")

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote summary figure: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="eight_word_ate_at_demo_ns")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_root = REPO_ROOT / "plots" / f"{args.task}_word_vs_nextchar"
    rnn_fig8, rnn_fig10, _ = run_for_objective(args.task, args.seed, out_root, "rnn")
    word_fig8, word_fig10, _ = run_for_objective(args.task, args.seed, out_root, "rnn_word")

    summary_path = out_root / f"{args.task}_word_vs_nextchar_summary.png"
    compose_summary(args.task, args.seed, rnn_fig8, rnn_fig10, word_fig8, word_fig10, summary_path)


if __name__ == "__main__":
    main()
