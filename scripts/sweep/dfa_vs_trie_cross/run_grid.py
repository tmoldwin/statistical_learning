"""Run all 50 controlled DFA-vs-Trie cross runs (5 vocabs x H in {32, 100} x 5 seeds) in parallel."""
from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from rnn.variant import EXP  # noqa: E402

OUT_ROOT = EXP / "dfa_vs_trie_cross_sgd_ns"
VOCABS = ("dfa13_trie60", "dfa25_trie60", "dfa49_trie60", "dfa25_trie30", "dfa25_trie120")
HS = (100, 32)
SEEDS = (1, 2, 3, 4, 5)


def run(job):
    vocab, h, s = job
    out = OUT_ROOT / f"{vocab}_h{h}"
    if (out / f"model_seed{s}.npz").is_file():
        return job, "skip"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}  # vocabulary order comes from a set
    with open(out / f"train_seed{s}.log", "w", encoding="utf-8", errors="replace") as log:
        rc = subprocess.call(
            [sys.executable, str(REPO / "scripts/sweep/dfa_vs_trie_cross/train_one.py"),
             "--vocab", vocab, "--hidden", str(h), "--seed", str(s)],
            stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(REPO),
        )
    return job, rc


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    if len(sys.argv) > 2:                      # e.g. "run_grid.py 25 100": only H = 100 (paper Fig A2)
        HS = tuple(int(h) for h in sys.argv[2:])
    # Largest/slowest first
    jobs = [(v, h, s) for h in HS for v in ("dfa49_trie60", "dfa25_trie120", "dfa25_trie60", "dfa25_trie30", "dfa13_trie60") for s in SEEDS]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for job, rc in ex.map(run, jobs):
            print(job, rc, flush=True)
    print("DONE", flush=True)
