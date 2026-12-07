# Why do weights grow with DFA size? (2026-12-07)

Not in the paper. Script: `scripts/h_sweep/compute_weight_growth_margin.py` -> `experiments/sgd_2d_100x100_rich/weight_margin.json`.
All 2,223 solved runs, final weights; the analysis keeps the 2,205 with H >= 8.

**Guess tested:** bigger DFAs pack states closer together, so the weights must grow to keep them apart.
**Result: wrong.**

| DFA | norm of W_hh | nearest-state distance | spread within a state | saturation (mean abs h) |
|---|---|---|---|---|
| 4-20 | 4.6 | 4.5 | 0.23 | 0.53 |
| 40-60 | 9.8 | 4.8 | 1.57 | 0.69 |
| 80-100 | 14.7 | 5.6 | 2.70 | 0.79 |

- The distance between nearest DFA states barely changes. It is unrelated to weight size (r = 0.04).
- Weight size tracks the **spread within a state** (r = 0.87): different prefixes of the same DFA state stay apart. This matches Fig 4F, where prefixes merge less in big DFAs.
- Weight size also tracks **saturation** (r = 0.62).
- Spread + saturation + nearest distance + H explain 94% of the variance in log norm of W_hh. DFA size + H explain 82%.

**Reading:** big-DFA networks keep more within-state (prefix/history) detail and run their units harder into saturation. That is where the extra weight goes. It is not about separating DFA states.
