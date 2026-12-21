# Dale's-Law Selectivity and ReLU Controls (2026-12-21)

## 1. Sweep Completion and Figures
- Finished the Dale's-law ReLU 100x100 sweep (`experiments/dale_paper/sgd_2d_100x100_rich/`): 2,500 / 2,500 runs completed, with 1,866 reaching 97% word accuracy and 1,507 tightly solved (`err_curve[-1] <= 0.03`).
- Finished the Dale's-law ReLU DFA x prefix grid sweep (`experiments/dale_paper/dfa_trie_grid_h50/`): 316 / 316 runs completed, with 281 reaching 97% word accuracy.
- Completed post-processing: `topk_dfa.json` (1,507 tightly-solved runs) and `pc_depth_sweep.json` (94 runs).
- Generated Dale figures in `paper/figures/dale/`:
  - `fig3_capacity_scaling.jpg`
  - `fig4_lookback_vs_prefix.jpg`
  - `figA1_dfa_trie_grid.jpg`
  - `figA2_training_dynamics.jpg`
  - `fig_dale_selectivity.jpg`
  - `fig_dale_exemplar_units.jpg`
  - `fig_dale_si_paired.jpg`
  - `fig_dale_vs_relu_si.jpg`

## 2. Single-Unit Selectivity in the 100x100 Dale Sweep
Across all 1,507 tightly-solved Dale runs (`fig_dale_si_paired.jpg`):
- Excitatory units (80%, readout): 1,506 / 1,507 (99.9%) increased DFA-state SI; mean $\Delta\text{SI} = +0.360$, median $+0.350$.
- Inhibitory units (20%, hidden): 1,472 / 1,507 (97.7%) increased DFA-state SI; mean $\Delta\text{SI} = +0.208$, median $+0.208$.
- Target selectivity across 120 stratified runs (`fig_dale_selectivity.jpg`): mean $\Delta\text{SI}$ was $+0.337$ (DFA), $+0.331$ (trie), $+0.267$ (k0), $+0.364$ (k1), $+0.359$ (k2), $+0.318$ (k3), and $+0.283$ (k4).
- Activity sparsity rose from 3.6% zero activations at initialization to 59.4% after training.

## 3. Decoupling ReLU from Dale's Law
- Updated `rnn/variant.py` so `RNN_VARIANT` supports `tanh` (default), `relu` (unconstrained ReLU), and `dale` (Dale's-law ReLU) independently.
- Updated `scripts/sweep/cpu_rnn.py` so `train(..., n_exc, relu=False)` separates the `relu` nonlinearity from the Dale's-law projection (`dale = n_exc > 0`).

## 4. 7-Word Lexicon Control: Unconstrained ReLU vs. Dale's-Law ReLU
Trained 3 unconstrained ReLU seeds (`1, 2, 3`) and 5 Dale's-law ReLU seeds (`1, 2, 3, 5, 7`) on the 7-word lexicon (`H=50`, vanilla SGD, `lr=0.01`, `steps=5000`, `scripts/sweep/run_dale_7word.py`). All runs solved below 3% word error with 0.0 Dale constraint violations in the Dale condition. Summary (`fig_dale_vs_relu_si.jpg`):

| Condition | Seed | Mean SI (init -> final) | $\Delta$SI | Median SI (init -> final) | SI > 0.8 (init -> final) | Zero frac (init -> final) | $\Delta$Zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unconstrained ReLU | 1 | 0.662 -> 0.591 | -0.071 | 0.644 -> 0.639 | 18% -> 4% | 0.502 -> 0.455 | -0.047 |
| Unconstrained ReLU | 2 | 0.682 -> 0.612 | -0.071 | 0.690 -> 0.611 | 18% -> 6% | 0.548 -> 0.436 | -0.111 |
| Unconstrained ReLU | 3 | 0.645 -> 0.617 | -0.028 | 0.662 -> 0.651 | 18% -> 2% | 0.488 -> 0.432 | -0.056 |
| Dale's-law ReLU | 1 | 0.360 -> 0.642 | +0.282 | 0.352 -> 0.692 | 0% -> 18% | 0.000 -> 0.451 | +0.451 |
| Dale's-law ReLU | 2 | 0.351 -> 0.662 | +0.311 | 0.341 -> 0.691 | 0% -> 18% | 0.000 -> 0.470 | +0.470 |
| Dale's-law ReLU | 3 | 0.380 -> 0.698 | +0.318 | 0.358 -> 0.717 | 0% -> 24% | 0.000 -> 0.487 | +0.487 |
| Dale's-law ReLU | 5 | 0.360 -> 0.714 | +0.354 | 0.349 -> 0.711 | 0% -> 26% | 0.000 -> 0.556 | +0.556 |
| Dale's-law ReLU | 7 | 0.367 -> 0.685 | +0.319 | 0.342 -> 0.729 | 0% -> 28% | 0.000 -> 0.509 | +0.509 |

- Across the 3 unconstrained ReLU seeds, training reduced mean prefix-state SI from 0.663 to 0.607 ($\Delta\text{SI} = -0.057$), reduced units with SI > 0.8 from 18% to 4%, and reduced zero fraction from 0.513 to 0.441.
- Across the 5 Dale's-law ReLU seeds, training increased mean prefix-state SI from 0.364 to 0.680 ($\Delta\text{SI} = +0.317$), increased units with SI > 0.8 from 0% to 22.8%, and increased zero fraction from 0.000 to 0.495.
- Non-negative input initialization starts Dale's-law networks in a dense, low-selectivity state; gradient descent under Dale's-law sign constraints and excitatory-only readout generates both sparsity and high single-unit selectivity during training.
