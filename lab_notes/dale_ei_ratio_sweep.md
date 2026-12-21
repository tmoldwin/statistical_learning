# Dale's-Law E/I Ratio Sweep (2026-12-21)

## Overview
We swept the excitatory-to-inhibitory (E/I) fraction of Dale's-law ReLU RNNs in 10% increments (0%–100% E) across three experimental scales:
1. The 7-word demo lexicon (`H = 50`, 5 seeds per ratio, 55 runs).
2. Ten exact 50-DFA-state vocabularies (`H = 80`, 110 Dale runs + 10 unconstrained ReLU controls).
3. Two 2D sweeps of minimal DFA size (10–100, step 10; 4 vocabularies per DFA size) × E/I ratio (10%–100% E): one at `H = 50` (spanning 20%–200% of `H`, 440 runs) and one at `H = 100` (spanning 10%–100% of `H`, 440 runs).

To support the 0% and 100% endpoints, `make_dale_signs` and `init_dale_weights` in `rnn/rnn_dyn.py` were updated to allow `e_fraction` in `[0.0, 1.0]`, and `train` in `scripts/sweep/cpu_rnn.py` gained an explicit `dale=False` flag so `n_exc = 0` with `dale=True` enforces Dale projection directly.

Main finding: single-unit DFA selectivity is nearly invariant across 40%–90% E on matched solvable tasks ($\text{SI}_E \approx 0.80$, $\text{SI}_I \approx 0.59\text{--}0.70$, consistently above unconstrained ReLU). The primary effect of E/I ratio is a trade-off between excitatory readout capacity (requiring enough E units, $\text{DFA} \lesssim 2.3 N_E$) and recurrent stability (requiring at least 10%–20% inhibitory units to prevent runaway excitatory saturation). Together these two constraints produce a capacity peak at 70%–80% E.

---

## 1. 7-Word Demo Lexicon (`H = 50`, 0%–100% E, 5 Seeds)
- Runner: `scripts/sweep/run_dale_ei_7word.py` (vanilla SGD, `lr = 0.01`, `seq_len = 20`, early stop at `<= 3%` word error for 3 consecutive evaluations, max 10,000 steps).
- Analysis & figure: `scripts/paper_figures/make_fig_dale_ei_7word.py` → `experiments/dale_ei_7word/analysis.json`, `paper/figures/dale/fig_dale_ei_7word.jpg`.

| E% | Solved | Steps | Final Err | $\Delta\text{SI}_{\text{DFA}}$ | $\text{SI}_E$ | $\text{SI}_I$ | Frac E (SI>0.8) | Frac I (SI>0.8) | $\text{Zero}_E$ | $\text{Zero}_I$ | $\text{Rate}_E$ | $\text{Rate}_I$ | $d_{90}$ | Margin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0/5 | — | 0.980 | +0.000 | — | 0.481 | — | 0.01 | — | 0.19 | — | 0.01 | 7.0 | 0.003 |
| 10% | 1/5 | 2025 | 0.224 | +0.147 | 0.873 | 0.491 | 0.80 | 0.02 | 0.66 | 0.29 | 0.97 | 0.26 | 3.0 | 0.966 |
| 20% | 5/5 | 1630 | 0.025 | +0.145 | 0.812 | 0.473 | 0.54 | 0.03 | 0.59 | 0.26 | 0.71 | 0.27 | 4.6 | 0.724 |
| 30% | 5/5 | 1495 | 0.020 | +0.144 | 0.805 | 0.425 | 0.45 | 0.00 | 0.59 | 0.18 | 0.58 | 0.30 | 4.6 | 0.757 |
| 40% | 5/5 | 1235 | 0.020 | +0.155 | 0.799 | 0.385 | 0.43 | 0.00 | 0.60 | 0.12 | 0.49 | 0.33 | 4.8 | 0.709 |
| 50% | 5/5 | 1230 | 0.019 | +0.205 | 0.813 | 0.388 | 0.52 | 0.01 | 0.60 | 0.15 | 0.42 | 0.34 | 5.0 | 0.718 |
| 60% | 5/5 | 1180 | 0.021 | +0.244 | 0.807 | 0.392 | 0.49 | 0.00 | 0.60 | 0.18 | 0.36 | 0.36 | 5.0 | 0.702 |
| 70% | 5/5 | 1225 | 0.022 | +0.280 | 0.799 | 0.392 | 0.47 | 0.00 | 0.59 | 0.21 | 0.35 | 0.43 | 5.0 | 0.721 |
| 80% | 5/5 | 1125 | 0.023 | +0.314 | 0.781 | 0.438 | 0.38 | 0.00 | 0.56 | 0.22 | 0.33 | 0.53 | 5.0 | 0.722 |
| 90% | 5/5 | 1210 | 0.025 | +0.353 | 0.784 | 0.434 | 0.42 | 0.00 | 0.57 | 0.28 | 0.32 | 0.74 | 4.4 | 0.781 |
| 100% | 4/5 | 1425 | 0.214 | +0.535 | 0.800 | — | 0.46 | — | 0.55 | — | 0.25 | — | 5.0 | 0.557 |

Key observations:
- At 0% E, `W_ho = 0` prevents gradients from reaching the hidden layer (0/5 solved; bias-only CE = 2.17; $\Delta\text{SI} = 0.000$).
- At 10% E (`N_E = 5` for 10 letters and 12 DFA states), only 1/5 seeds solved. From 20% to 90% E, 5/5 seeds solved, with fastest convergence at 80% E (1,125 steps). At 100% E, 4/5 solved (1,425 steps) while seed 7 diverged after reaching 1.6% error (`err = 1.0`, `ce = 15.86`), and 1.5% of units died.
- Mean $\text{SI}_E$ remained flat at 0.781–0.813 across 20%–100% E; mean $\text{SI}_I$ remained near its 0.40 initialization baseline (0.385–0.491). The linear rise in population-mean SI (`all`) with E% is purely the population-weighted mixture $f_E \text{SI}_E + (1 - f_E) \text{SI}_I$.
- Firing rates compensated inversely for subpopulation size: as E% rose from 10% to 90%, mean E rate fell from 0.97 to 0.32 while mean I rate rose from 0.26 to 0.74 (crossing at 60% E, both 0.36).

---

## 2. Ten Exact 50-DFA Vocabularies (`H = 80`, 0%–100% E, 25k Steps)
- Script: `scripts/sweep/run_dale_ei_50dfa.py` → `experiments/dale_ei_50dfa/results.json`, `paper/figures/dale/fig_dale_ei_50dfa.jpg`.
- Vocabularies: 10 distinct prefix-free mixed-length (4–6 char) vocabularies with exact minimal DFA size 50 (`trie_n` 64–70, 13–16 words each). Training: Numba float32 SGD (`lr = 0.01`, `T_BPTT = 16`, 25,000 steps) plus 10 matched unconstrained ReLU controls.

| E% | Ever ≥97% | Tight ≤3% | Steps | Final Err | $\text{SI}_E$ | $\text{SI}_I$ | Frac E (SI>0.8) | Frac I (SI>0.8) | $d_{90}$ | Margin | $\text{LDA}_{\text{DFA}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0/10 | 0/10 | — | 1.000 | — | 0.578 | — | 0.00 | 13.2 | 0.000 | 0.941 |
| 10% | 0/10 | 0/10 | — | 0.478 | 0.793 | 0.846 | 0.44 | 0.77 | 5.2 | 3.098 | 0.677 |
| 20% | 5/10 | 1/10 | 10600 | 0.181 | 0.769 | 0.768 | 0.36 | 0.34 | 10.2 | 1.829 | 0.879 |
| 30% | 7/10 | 3/10 | 9286 | 0.175 | 0.800 | 0.728 | 0.50 | 0.22 | 11.6 | 1.530 | 0.916 |
| 40% | 9/10 | 5/10 | 8722 | 0.142 | 0.810 | 0.729 | 0.60 | 0.19 | 12.1 | 1.539 | 0.936 |
| 50% | 9/10 | 5/10 | 6778 | 0.062 | 0.817 | 0.722 | 0.64 | 0.20 | 11.6 | 1.460 | 0.950 |
| 60% | 10/10 | 6/10 | 6750 | 0.141 | 0.745 | 0.655 | 0.61 | 0.18 | 12.0 | 1.182 | 0.858 |
| 70% | 9/10 | 8/10 | 5333 | 0.121 | 0.816 | 0.686 | 0.64 | 0.07 | 14.2 | 1.233 | 0.970 |
| 80% | 10/10 | 10/10 | 5700 | 0.018 | 0.815 | 0.700 | 0.63 | 0.08 | 13.3 | 1.316 | 0.959 |
| 90% | 9/10 | 7/10 | 4889 | 0.119 | 0.733 | 0.610 | 0.61 | 0.06 | 14.2 | 0.920 | 0.889 |
| 100% | 0/10 | 0/10 | — | 1.000 | 0.000 | — | 0.00 | — | 0.0 | 0.000 | 0.000 |
| ReLU | 10/10 | 9/10 | 4350 | 0.017 | 0.738 | — | 0.22 | — | 14.4 | 0.878 | 1.000 |

Key observations:
- 80% E was the only Dale ratio achieving 10/10 ever-solved and 10/10 tightly solved (`final_word_err = 0.018`, matching ReLU at 0.017, with 0.0% dead units).
- 100% E failed on all 10 vocabularies (0/10 solved; activations saturated to `PRE_CLIP = 50`).
- On 50-DFA tasks, I units also became selective ($\text{SI}_I = 0.69\text{--}0.77$ at 20%–80% E), with their high-selectivity fraction decreasing from 0.34 (20% E) to 0.06–0.08 (70%–90% E) as fewer I units pooled over more states. E units reached 0.60–0.64 with $\text{SI} > 0.8$, nearly 3× unconstrained ReLU (0.22).

---

## 3. 2D Sweep: Minimal DFA Size (10–100) × E/I Ratio (10%–100% E)
- Sweep script: `scripts/sweep/run_dale_ei_x_dfa_h100.py` (supports `--H 50` and `--H 100`; 4 vocabularies per DFA size = 40 vocabularies; 400 Dale + 40 ReLU runs per `H`).
- Line-plot script: `scripts/paper_figures/make_fig_dale_ei_x_dfa_lines.py`.
- Paired (init → trained) 3-panel script: `scripts/paper_figures/make_fig_dale_ei_paired.py` → `paper/figures/dale/fig_dale_ei_paired_50dfa.jpg`, `paper/figures/dale/fig_dale_ei_paired_h50.jpg`.
- Outputs:
  - `H = 50` (20%–200% of `H`): `experiments/dale_ei_x_dfa_h50/results.json`, `paper/figures/dale/fig_dale_ei_x_dfa_h50.jpg`, `paper/figures/dale/fig_dale_ei_x_dfa_h50_lines.jpg`.
  - `H = 100` (10%–100% of `H`): `experiments/dale_ei_x_dfa_h100/results.json`, `paper/figures/dale/fig_dale_ei_x_dfa_h100.jpg`, `paper/figures/dale/fig_dale_ei_x_dfa_h100_lines.jpg`.

### Marginal Summary at `H = 50` (40 Runs per E%, DFA 20%–200% of `H`)

| E% ($N_E$) | Ever ≥97% | Tight ≤3% | Max DFA (%H) | $\text{SI}_E$ | $\text{SI}_I$ | Frac E (SI>0.8) | Frac I (SI>0.8) | $d_{90}$ | Margin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% (5) | 3/40 | 2/40 | 10 (20%) | 0.714 | 0.654 | 0.10 | 0.12 | 5.0 | 0.650 |
| 20% (10) | 6/40 | 5/40 | 40 (80%) | 0.757 | 0.653 | 0.34 | 0.11 | 5.0 | 2.079 |
| 30% (15) | 15/40 | 11/40 | 70 (140%) | 0.806 | 0.683 | 0.56 | 0.18 | 6.2 | 2.407 |
| 40% (20) | 19/40 | 16/40 | 50 (100%) | 0.799 | 0.617 | 0.48 | 0.06 | 7.6 | 1.730 |
| 50% (25) | 27/40 | 23/40 | 80 (160%) | 0.809 | 0.638 | 0.57 | 0.07 | 9.2 | 1.763 |
| 60% (30) | 32/40 | 20/40 | 90 (180%) | 0.811 | 0.641 | 0.59 | 0.11 | 9.4 | 1.708 |
| 70% (35) | 35/40 | 29/40 | 90 (180%) | 0.812 | 0.664 | 0.59 | 0.14 | 10.1 | 1.824 |
| 80% (40) | 36/40 | 29/40 | 90 (180%) | 0.814 | 0.653 | 0.61 | 0.09 | 10.7 | 1.686 |
| 90% (45) | 30/40 | 26/40 | 90 (180%) | 0.809 | 0.640 | 0.59 | 0.06 | 10.5 | 1.496 |
| 100% (50) | 5/40 | 5/40 | 20 (40%) | 0.885 | — | 0.80 | — | 6.8 | 0.868 |
| ReLU | 40/40 | 38/40 | 100 (200%) | 0.755 | — | 0.29 | — | 13.6 | 1.232 |

### Marginal Summary at `H = 100` (40 Runs per E%, DFA 10%–100% of `H`)
- 10%–30% E climbed linearly along the readout bottleneck (7/40 → 16/40 → 24/40 ever-solved; max tight DFA 20 → 40 → 80).
- 50%–90% E formed a flat solved plateau (35–38/40 ever-solved, 26–27/40 tightly solved, reaching DFA 90–100).
- 100% E dropped abruptly to 6/40 ever-solved (5/40 tight, max DFA 20; 0% solved for all DFA $\ge 30$).
- Across solved runs, Dale E units had mean $\text{SI}_E = 0.81\text{--}0.83$ and 0.58–0.67 with $\text{SI} > 0.8$, compared to 0.747 and 0.25 in unconstrained ReLU (40/40 ever, 39/40 tight).

---

## 4. Takeaways
1. **Selectivity is insensitive to the exact E/I ratio.** On matched solvable tasks (`H = 50`, DFA 20%–80% of `H`, requiring $\ge 75\%$ solved), $\text{SI}_E$ stayed flat at ~0.80 and $\text{SI}_I$ stayed flat at ~0.59 across 40%–90% E. The elevated single-unit selectivity relative to unconstrained ReLU (0.735) is driven by Dale's-law sign constraints and E-only readout once any inhibition is present.
2. **E/I ratio sets the capacity-stability envelope.** Low E% bottlenecks the E-only readout ($\text{DFA} \lesssim 2.3 N_E$), while 0% I (100% E) causes excitatory runaway and caps solvability at DFA $\le 20$ ($\le 40\%$ of `H` at `H = 50`). Keeping 10%–30% inhibition stabilizes recurrent dynamics across tasks up to 180%–200% of `H`, producing a broad capacity optimum at 70%–80% E.
3. **Role in the paper.** The E/I ratio sweep fits best as a concise robustness control confirming that single-unit selectivity and DFA geometry hold across 40%–90% E and that inhibition is required to stabilize Dale's-law networks on complex vocabularies.

---

## 5. Controlling for Current-Character (`k0`) Confound: True DFA Selectivity Beyond `k0`
At initialization, feedforward input $W_{xh}$ ($O(0.01)$) dominates the recurrent term $W_{hh} h_{t-1}$ ($O(10^{-4})$), so $h_t$ is nearly deterministic given the current character $k_0$. Because each DFA state in a vocabulary automaton is entered by a specific character, raw $\text{SI}_{\text{DFA}}$ at initialization inherits current-character sparsity (`0.666` for zero-mean ReLU vs. `0.477` for positive-input Dale).

To isolate learned DFA selectivity beyond `k0`, we computed two controlled metrics on the 10 exact 50-DFA vocabularies (`H = 80`, 20%–90% E + unconstrained ReLU, `scripts/paper_figures/make_fig_dale_dfa_beyond_k0.py` → `experiments/dale_ei_50dfa/dfa_beyond_k0.json`, `paper/figures/dale/fig_dale_dfa_beyond_k0.jpg`):
1. **Within-character DFA SI ($\text{SI}_{\text{DFA} \mid k_0}$):** SI computed only across distinct DFA states that share the same current character, averaged over characters.
2. **Extra DFA variance ($\Delta R^2_{\text{DFA} - k_0} = R^2_{\text{DFA}} - R^2_{k_0}$):** fraction of total single-unit firing-rate variance explained by DFA state beyond `k0`.

| Group (tight-solved) | Raw $\text{SI}_{\text{DFA}}$ (init → trained) | $\text{SI}_{\text{DFA} \mid k_0}$ (init → trained) | $R^2_{k_0}$ (init → trained) | $\Delta R^2_{\text{DFA} - k_0}$ (init → trained) |
|---|---:|---:|---:|---:|
| Dale E units | 0.477 → 0.812 (+0.335) | 0.124 → 0.836 (+0.712) | 0.979 → 0.442 | 0.000 → 0.528 |
| Dale I units | 0.471 → 0.707 (+0.236) | 0.125 → 0.764 (+0.639) | 0.979 → 0.331 | 0.000 → 0.612 |
| Unconstrained ReLU | 0.666 → 0.737 (+0.071) | 0.131 → 0.787 (+0.656) | 0.996 → 0.444 | 0.000 → 0.530 |

Key finding:
- At initialization, $R^2_{k_0} = 0.979\text{--}0.996$ and $\Delta R^2_{\text{DFA} - k_0} = 0.000$ in all three groups, confirming that high initial raw SI in unconstrained ReLU is a `k0` feedforward rectification effect.
- After training, unconstrained ReLU also learns large single-unit DFA selectivity beyond `k0` ($\text{SI}_{\text{DFA} \mid k_0}$: `0.131 → 0.787`, $\Delta R^2_{\text{DFA} - k_0}$: `0.000 → 0.530`). Dale's law adds a further +0.049 in within-character SI for E units (`0.836` vs. `0.787`) and yields higher recurrent DFA variance fraction in I units (`0.612` vs. `0.530`), while remaining invariant across E/I ratios from 20% to 90% E.
