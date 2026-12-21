"""Sweep Dale's-law E/I ratio (10% to 90% E in 10% steps) on the 7-word demo lexicon.

Same setup as scripts/sweep/run_dale_7word.py:
  H=50, vanilla SGD, lr=0.01, seq_len=20, no dropout/L2, early stop at <=3% word err (patience 3).
Writes experiments/dale_ei_7word/e<pct>/model_seed<k>.npz and summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiment import TASKS  # noqa: E402
from rnn.rnn_dyn import dale_violation_fraction  # noqa: E402
from task import REGIMES, generate_sequence  # noqa: E402

WORDS = ["ate", "cat", "hat", "plate", "plum", "slate", "slum"]
OUT_ROOT = REPO / "experiments" / "dale_ei_7word"
E_FRACS = [round(0.1 * k, 1) for k in range(0, 11)]  # 0.0 .. 1.0
SEEDS = (1, 2, 3, 5, 7)
TASK = "dale_ei_7word"
HIDDEN, SEQ_LEN, LR = 50, 20, 0.01
TARGET, PATIENCE = 0.03, 3


def tag_for(e_frac: float) -> str:
    return f"e{int(round(e_frac * 100)):02d}"


def train_one(e_frac: float, seed: int, steps: int) -> None:
    REGIMES[TASK] = WORDS
    TASKS[TASK] = {
        "regime": TASK, "word_space": False, "target_word_error_frac": TARGET,
        "early_stop_patience": PATIENCE, "min_checkpoint_iter": 100, "viz_length": 80,
        "eval_interval": 25, "metric_rollout_len": 1000, "train_ratio": 0.9,
    }
    tag = tag_for(e_frac)
    sys.argv = [
        "min_char_rnn.py", "--exp", TASK, "--seed", str(seed), "--steps", str(steps),
        "--input", str(OUT_ROOT / f"input_seed{seed}.txt"),
        "--model", str(OUT_ROOT / tag / f"model_seed{seed}.npz"),
        "--hidden-size", str(HIDDEN), "--sequence-length", str(SEQ_LEN),
        "--optimizer", "sgd", "--learning-rate", str(LR), "--save-snapshots",
        "--dale", "--e-fraction", f"{e_frac:.2f}",
    ]
    runpy.run_path(str(REPO / "rnn" / "min_char_rnn.py"), run_name="__main__")


def launch(job: tuple[float, int], steps: int) -> dict:
    e_frac, seed = job
    tag = tag_for(e_frac)
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
        "PYTHONHASHSEED": "0",
    }
    log = OUT_ROOT / tag / f"train_seed{seed}.log"
    with log.open("w", encoding="utf-8") as f:
        subprocess.run(
            [sys.executable, __file__, "--worker", f"{e_frac:.2f}", str(seed), "--steps", str(steps)],
            stdout=f, stderr=subprocess.STDOUT, env=env, check=True,
        )
    return summarize(e_frac, seed)


def summarize(e_frac: float, seed: int) -> dict:
    tag = tag_for(e_frac)
    z = np.load(OUT_ROOT / tag / f"model_seed{seed}.npz", allow_pickle=True)
    its, err = z["metric_iterations"], z["metric_word_error_frac"]
    solved = len(err) >= PATIENCE and bool(np.all(err[-PATIENCE:] <= TARGET))
    return {
        "e_frac": e_frac,
        "n_exc": int(np.sum(z["dale_sign"] > 0)),
        "n_inh": int(np.sum(z["dale_sign"] < 0)),
        "seed": seed,
        "solved": solved,
        "stop_iter": int(its[-1]),
        "final_word_err": float(err[-1]),
        "best_word_err": float(np.min(err)),
        "final_val_ce": float(z["metric_val_ce"][-1]),
        "violation_frac": dale_violation_fraction(
            z["weights_input_to_hidden"], z["weights_hidden_to_hidden"],
            z["weights_hidden_to_output"], z["dale_sign"],
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--e-fracs", type=float, nargs="+", default=E_FRACS)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--worker", nargs=2, metavar=("E_FRAC", "SEED"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        train_one(float(a.worker[0]), int(a.worker[1]), a.steps)
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for ef in a.e_fracs:
        (OUT_ROOT / tag_for(ef)).mkdir(parents=True, exist_ok=True)
    for s in a.seeds:
        (OUT_ROOT / f"input_seed{s}.txt").write_text(
            generate_sequence(WORDS, 60_000, seed=100 + s), encoding="utf-8",
        )
    jobs = [(ef, s) for ef in a.e_fracs for s in a.seeds]
    rows = []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for row in ex.map(lambda j: launch(j, a.steps), jobs):
            rows.append(row)
            print(
                f"e={row['e_frac']:.1f} seed={row['seed']} solved={row['solved']} "
                f"iter={row['stop_iter']} err={row['final_word_err']:.4f} "
                f"best={row['best_word_err']:.4f} ce={row['final_val_ce']:.4f}",
                flush=True,
            )
    (OUT_ROOT / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved {OUT_ROOT / 'summary.json'} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
