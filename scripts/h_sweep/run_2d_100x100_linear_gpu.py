"""Comprehensive square 100x100 linear 2D (DFA size x hidden size H) vanilla SGD sweep.

Grid (100% linear, uniform step = 4 on both axes):
  - Minimal DFA states: 4, 8, 12, ..., 100  (25 linear rows)
    -> 2 distinct prefix-free mixed-length (4-6 char) vocabularies per DFA = 50 vocabs
  - Hidden size H:      4, 8, 12, ..., 100  (25 linear columns)
  - Total models:       25 x 25 x 2 = 1,250 full vanilla SGD Elman RNNs
    (lr = 0.01, grad clip [-5, 5], T = 16, 25,000 steps, no dropout, no L2).

Computes in one pass:
  - Iterations to solve (word acc >= 0.97, evaluated every 500 steps; NaN = unsolved)
  - 2-back decay (peak - final across 12 log-spaced snapshots)
  - Prev-word 2-back excess over exact minimal-DFA oracle
  - Normalized trie gap recovered (0 = DFA oracle, 1 = full trie)
  - Effective dimensionality (PR)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]

from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from run_2d_dfa_h_linear_gpu import (  # noqa: E402
    BURN,
    LR,
    T_BPTT,
    compute_word_accuracy,
    forward_hidden_jit,
    free_generate_gpu,
    prepare_probe_meta,
    probe_batch_worker,
    train_chunk_jit,
)

OUT_ROOT = REPO / "experiments" / "sgd_2d_100x100_linear"
OUT_JSON = OUT_ROOT / "dfa_h_100x100_2d.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_dfa_h_capacity_phase.jpg"

DFA_TARGETS = list(range(4, 101, 4))     # 25 linear rows: 4, 8, ..., 100
H_VALUES = list(range(4, 101, 4))        # 25 linear cols: 4, 8, ..., 100
N_REPS = 2
TOTAL_STEPS = 25000
EVAL_EVERY = 500
TARGET_ACC = 0.97
GEN_LEN = 800
SNAP_STEPS = [0, 150, 350, 650, 1100, 1800, 3000, 5000, 8000, 12000, 18000, 25000]
ALPHABET = list("abcdefghiklmnoprstuv")  # 20 letters


def build_100x100_vocab_bank() -> list[dict]:
    """Build 2 distinct prefix-free mixed-length (4-6 char) vocabularies per DFA 4..100."""
    rng = random.Random(2026)
    found: dict[int, list[list[str]]] = {d: [] for d in DFA_TARGETS}
    seen: set[tuple[str, ...]] = set()

    # For DFA=4, use 2-word 3-letter rhyming pairs with distinct letters (exact DFA=4)
    for rep in range(N_REPS):
        while True:
            c1, c2, s1, s2 = rng.sample(ALPHABET, 4)
            w = sorted([c1 + s1 + s2, c2 + s1 + s2])
            if tuple(w) not in seen and len(build_minimized_vocabulary_automaton(w).dfa.states) == 4:
                seen.add(tuple(w))
                found[4].append(w)
                break

    for target in DFA_TARGETS[1:]:
        attempts = 0
        while len(found[target]) < N_REPS:
            attempts += 1
            if attempts > 12000:
                raise RuntimeError(f"Could not find {N_REPS} vocabs for DFA={target}")
            nw = max(2, int(round(target / 3.8)) + rng.randint(-3, 4))
            words: list[str] = []
            while len(words) < nw:
                w = "".join(rng.choices(ALPHABET, k=rng.choice((4, 5, 6))))
                if any(w.startswith(u) or u.startswith(w) for u in words):
                    continue
                words.append(w)
            wt = tuple(sorted(words))
            if wt in seen:
                continue
            d = len(build_minimized_vocabulary_automaton(list(wt)).dfa.states)
            if d in found and len(found[d]) < N_REPS:
                seen.add(wt)
                found[d].append(list(wt))

    vocabs = []
    for d in DFA_TARGETS:
        for rep, words in enumerate(found[d]):
            chars = sorted(set("".join(words)))
            trie_n = len(set(w[:i] for w in words for i in range(1, len(w) + 1)))
            vocabs.append({
                "vid": len(vocabs),
                "dfa_n": d,
                "rep": rep,
                "words": words,
                "chars": chars,
                "trie_n": trie_n,
                "n_words": len(words),
            })
    return vocabs


def run_bucket(
    bucket_hs: list[int],
    vocabs: list[dict],
    meta_list: list[dict],
    oracles: dict[int, dict],
    device: torch.device,
    pool: ProcessPoolExecutor,
) -> list[dict]:
    H_pad = max(bucket_hs)
    V_pad = max(len(v["chars"]) for v in vocabs)
    jobs = [(v, H) for v in vocabs for H in bucket_hs]
    B = len(jobs)
    t0 = time.perf_counter()

    stream_len = TOTAL_STEPS * T_BPTT + 1
    streams_np = np.zeros((B, stream_len), dtype=np.int64)
    probe_max_len = max(len(m["seq_idx"]) for m in meta_list)
    probe_np = np.zeros((B, probe_max_len), dtype=np.int64)
    h_mask_np = np.zeros((B, H_pad), dtype=np.float32)
    v_mask_np = np.full((B, V_pad), -1e9, dtype=np.float32)

    for b, (v, H) in enumerate(jobs):
        vid = v["vid"]
        c2i = meta_list[vid]["c2i"]
        rng_s = np.random.default_rng(20000 + vid * 1000 + H)
        words_v = v["words"]
        min_len = min(len(w) for w in words_v)
        n_draw = (stream_len // max(min_len, 1)) + 32
        txt = "".join(words_v[i] for i in rng_s.integers(0, len(words_v), size=n_draw))
        streams_np[b] = [c2i[c] for c in txt[:stream_len]]
        seq_p = meta_list[vid]["seq_idx"]
        probe_np[b, : len(seq_p)] = seq_p
        h_mask_np[b, :H] = 1.0
        v_mask_np[b, : len(v["chars"])] = 0.0

    gen = torch.Generator(device="cpu").manual_seed(42 + H_pad)
    Wxh_cpu = torch.randn((B, H_pad, V_pad), generator=gen) * 0.01
    Whh_cpu = torch.randn((B, H_pad, H_pad), generator=gen) * 0.01
    Why_cpu = torch.randn((B, V_pad, H_pad), generator=gen) * 0.01
    for b, (v, H) in enumerate(jobs):
        V_b = len(v["chars"])
        Wxh_cpu[b, H:, :] = 0.0; Wxh_cpu[b, :, V_b:] = 0.0
        Whh_cpu[b, H:, :] = 0.0; Whh_cpu[b, :, H:] = 0.0
        Why_cpu[b, V_b:, :] = 0.0; Why_cpu[b, :, H:] = 0.0

    # Union of snapshot steps and eval steps
    snap_set = {s: i for i, s in enumerate(SNAP_STEPS)}
    eval_set = set(range(EVAL_EVERY, TOTAL_STEPS + 1, EVAL_EVERY))
    milestones = sorted(set(SNAP_STEPS) | eval_set)

    k2_snaps = np.zeros((B, len(SNAP_STEPS)), dtype=np.float32)
    solved_at = np.full(B, np.nan, dtype=np.float32)
    seed_x = torch.tensor([meta_list[v["vid"]]["c2i"][v["words"][0][0]] for v, _ in jobs],
                          device=device, dtype=torch.long)

    with torch.no_grad():
        Wxh = Wxh_cpu.to(device); Whh = Whh_cpu.to(device); Why = Why_cpu.to(device)
        bh = torch.zeros((B, H_pad), device=device); by = torch.zeros((B, V_pad), device=device)
        h = torch.zeros((B, H_pad), device=device)
        h_mask = torch.from_numpy(h_mask_np).to(device)
        v_mask = torch.from_numpy(v_mask_np).to(device)
        stream = torch.from_numpy(streams_np).to(device)
        probe_seq = torch.from_numpy(probe_np).to(device)

        prev_step = 0
        final_ce = None
        final_results = None

        for step in milestones:
            delta = step - prev_step
            if delta > 0:
                h = train_chunk_jit(Wxh, Whh, Why, bh, by, h, h_mask, v_mask, stream, LR, prev_step, delta, T_BPTT)
                prev_step = step

            if step in eval_set:
                unsolved = np.where(np.isnan(solved_at))[0]
                if len(unsolved) > 0:
                    gen_ids = free_generate_gpu(Wxh, Whh, Why, bh, by, h_mask, v_mask, seed_x, GEN_LEN)
                    for b in unsolved:
                        v = jobs[b][0]
                        s_gen = "".join(v["chars"][idx] for idx in gen_ids[b])
                        if compute_word_accuracy(s_gen, v["words"]) >= TARGET_ACC:
                            solved_at[b] = float(step)

            if step in snap_set:
                si = snap_set[step]
                H_probe, val_ce = forward_hidden_jit(Wxh, Whh, Why, bh, by, h_mask, v_mask, probe_seq, BURN)
                H_probe_np = H_probe.cpu().numpy()
                if si < len(SNAP_STEPS) - 1:
                    tasks = [("single", H_probe_np[b, : len(meta_list[v["vid"]]["y_k2"]), :H], meta_list[v["vid"]]["y_k2"])
                             for b, (v, H) in enumerate(jobs)]
                    k2_snaps[:, si] = list(pool.map(probe_batch_worker, tasks, chunksize=16))
                else:
                    final_ce = val_ce.cpu().numpy()
                    tasks = [
                        ("final_bundle", H_probe_np[b, : len(meta_list[v["vid"]]["y_k2"]), :H],
                         (meta_list[v["vid"]]["y_dfa"], meta_list[v["vid"]]["y_trie"],
                          meta_list[v["vid"]]["y_k2"], meta_list[v["vid"]]["m_same2"]))
                        for b, (v, H) in enumerate(jobs)
                    ]
                    final_results = list(pool.map(probe_batch_worker, tasks, chunksize=16))
                    for b, res in enumerate(final_results):
                        k2_snaps[b, si] = res[2]
                n_sol = int(np.sum(~np.isnan(solved_at)))
                print(f"  [H={bucket_hs[0]}..{bucket_hs[-1]}, B={B}] step {step:5d}/{TOTAL_STEPS} solved={n_sol}/{B} ({time.perf_counter()-t0:.1f}s)", flush=True)

    rows = []
    for b, (v, H) in enumerate(jobs):
        vid = v["vid"]
        o = oracles[vid]
        dfa_acc, trie_acc, k2_all, k2_out, k2_in, pr, d90 = final_results[b]
        k2_peak = float(np.nanmax(k2_snaps[b]))
        k2_final = float(k2_snaps[b, -1])
        rows.append({
            "vid": vid,
            "dfa_n": v["dfa_n"],
            "trie_n": v["trie_n"],
            "n_words": v["n_words"],
            "rep": v["rep"],
            "H": H,
            "iters_to_solve": None if np.isnan(solved_at[b]) else float(solved_at[b]),
            "val_ce": float(final_ce[b]),
            "dfa_acc": float(dfa_acc),
            "trie_acc": float(trie_acc),
            "trie_excess": float(max(0.0, trie_acc - o["trie_oracle"])),
            "k2_peak": k2_peak,
            "k2_final": k2_final,
            "k2_decay": float(max(0.0, k2_peak - k2_final)),
            "k2_out": float(k2_out),
            "k2_out_excess": float(max(0.0, k2_out - o["k2_out_oracle"])),
            "pr": float(pr),
            "d90": int(d90),
        })
    return rows


def plot_100x100_phase_diagram(data: dict) -> None:
    runs = data["runs"]
    oracles = {int(k): v for k, v in data["oracles"].items()}
    dfas = data["dfa_targets"]
    hs = data["h_values"]
    dfa_idx = {d: i for i, d in enumerate(dfas)}
    h_idx = {h: j for j, h in enumerate(hs)}

    def grid(fn) -> np.ndarray:
        acc = np.zeros((len(dfas), len(hs)), dtype=float)
        cnt = np.zeros((len(dfas), len(hs)), dtype=float)
        for r in runs:
            v = fn(r, oracles[r["vid"]])
            if v is not None and not np.isnan(v):
                acc[dfa_idx[r["dfa_n"]], h_idx[r["H"]]] += v
                cnt[dfa_idx[r["dfa_n"]], h_idx[r["H"]]] += 1.0
        return np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)

    G_iters = grid(lambda r, o: np.log10(r["iters_to_solve"]) if r.get("iters_to_solve") else float("nan"))
    G_dec = grid(lambda r, o: r["k2_decay"])
    G_k2ex = grid(lambda r, o: r["k2_out_excess"])
    G_tri_norm = grid(lambda r, o: np.clip((r["trie_acc"] - o["trie_oracle"]) / max(1.0 - o["trie_oracle"], 0.05), 0.0, 1.0))
    G_pr = grid(lambda r, o: r["pr"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.8})
    fig = plt.figure(figsize=(13.6, 8.6), facecolor="white")
    gs = fig.add_gridspec(2, 6, hspace=0.34, wspace=0.55)
    axA = fig.add_subplot(gs[0, 0:2])
    axB = fig.add_subplot(gs[0, 2:4])
    axC = fig.add_subplot(gs[0, 4:6])
    axD = fig.add_subplot(gs[1, 1:3])
    axE = fig.add_subplot(gs[1, 3:5])

    dh = hs[1] - hs[0]
    dd = dfas[1] - dfas[0]
    extent = [hs[0] - dh / 2, hs[-1] + dh / 2, dfas[0] - dd / 2, dfas[-1] + dd / 2]

    cmap_iters = plt.get_cmap("plasma_r").copy()
    cmap_iters.set_bad("#DCDCDC")

    panels = [
        (axA, "A", "Iterations to solve (log₁₀, ≤3% err)", G_iters, cmap_iters, 2.7, 4.4, "#FF3B30"),
        (axB, "B", "2-back decay (peak − final)", G_dec, "magma", 0.0, 0.28, "#FF3B30"),
        (axC, "C", "Prev-word 2-back (excess over DFA)", G_k2ex, "YlGnBu", 0.0, 0.80, "#FF3B30"),
        (axD, "D", "Trie gap recovered (0 = DFA, 1 = trie)", G_tri_norm, "PuRd", 0.0, 1.0, "#111111"),
        (axE, "E", "Effective dimensionality (PR)", G_pr, "cividis", 1.5, 22.0, "#FF3B30"),
    ]

    diag = np.linspace(dfas[0], dfas[-1], 200)

    for idx, (ax, lbl, title, G, cmap, vmin, vmax, line_col) in enumerate(panels):
        im = ax.imshow(G, origin="lower", aspect="equal", extent=extent,
                       cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")

        ax.plot(diag, diag, color=line_col, ls="--", lw=2.1, alpha=0.92)
        if idx == 0:
            ax.text(60, 51, "H = DFA", color="#FF3B30", fontsize=8.8, fontweight="bold",
                    rotation=45, ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.86))
            ax.text(6.5, 80, "unsolved", color="#333333", fontsize=8.0, fontweight="bold",
                    rotation=90, ha="center", va="center")

        ax.set_xlim(2, 102)
        ax.set_ylim(2, 102)
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_xlabel("hidden size H", fontsize=9.8)
        ax.set_ylabel("minimal DFA states", fontsize=9.8)
        ax.set_title(title, fontsize=10.1, fontweight="bold", pad=6)
        ax.text(-0.16, 1.05, lbl, transform=ax.transAxes, fontsize=14.2, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=8.3)

    fig.suptitle(
        "Square 100×100 linear 2D capacity phase diagram: minimal DFA (4–100) × hidden size H (4–100)\n"
        "(50 artificial prefix-free mixed-length vocabularies, 1,250 vanilla SGD runs; dashed = 45° H = DFA)",
        fontsize=10.8, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(top=0.89, bottom=0.07, left=0.06, right=0.96)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        plot_100x100_phase_diagram(data)
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    t0 = time.perf_counter()
    vocabs = build_100x100_vocab_bank()
    print(f"Built {len(vocabs)} prefix-free mixed-length vocabs across DFA {DFA_TARGETS[0]}..{DFA_TARGETS[-1]}", flush=True)
    meta_list, oracles = prepare_probe_meta(vocabs)
    print(f"Computed exact DFA oracles for all {len(vocabs)} vocabs ({time.perf_counter() - t0:.1f}s)", flush=True)

    buckets = [
        [h for h in H_VALUES if h <= 52],   # 13 Hs x 50 = 650 models (H_pad = 52)
        [h for h in H_VALUES if h > 52],    # 12 Hs x 50 = 600 models (H_pad = 100)
    ]

    all_runs = []
    n_workers = min(20, max(4, (os.cpu_count() or 8) - 4))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for bi, b_hs in enumerate(buckets):
            ckp = OUT_ROOT / f"bucket_{bi}.json"
            if ckp.exists():
                b_rows = json.loads(ckp.read_text(encoding="utf-8"))
                print(f"Loaded cached bucket {bi} ({len(b_rows)} runs)", flush=True)
            else:
                print(f"Running bucket {bi + 1}/{len(buckets)}: H={b_hs[0]}..{b_hs[-1]} ({len(b_hs) * len(vocabs)} models)...", flush=True)
                b_rows = run_bucket(b_hs, vocabs, meta_list, oracles, device, pool)
                ckp.write_text(json.dumps(b_rows), encoding="utf-8")
            all_runs.extend(b_rows)

    out_data = {
        "dfa_targets": DFA_TARGETS,
        "h_values": H_VALUES,
        "n_reps": N_REPS,
        "total_steps": TOTAL_STEPS,
        "lr": LR,
        "vocabs": vocabs,
        "oracles": {str(k): v for k, v in oracles.items()},
        "runs": all_runs,
    }
    OUT_JSON.write_text(json.dumps(out_data), encoding="utf-8")
    print(f"Saved {len(all_runs)} runs to {OUT_JSON} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    plot_100x100_phase_diagram(out_data)


if __name__ == "__main__":
    main()
