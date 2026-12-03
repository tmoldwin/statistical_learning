# Active Minimal Automata and Passive Fading Echoes: Capacity Phase Transitions and Dimensionality Scaling in Predictive Recurrent Networks

**Toviah Moldwin, Raneem Mahajne, and Idan Segev**  
Edmond and Lily Safra Center for Brain Sciences, The Hebrew University of Jerusalem

---

## Abstract

What internal state representation does a recurrent neural network (RNN) build when trained solely on next-symbol prediction over unsegmented symbol streams? Formal language theory defines two sharply contrasted canonical structures for a finite prefix-free vocabulary $\mathcal{V}$: the lossless **prefix tree (trie)** $\mathcal{T}(\mathcal{V})$, which assigns a distinct state to every partial word, and the maximally compressed **Myhill–Nerode minimal deterministic finite automaton (minimal DFA)** $\mathcal{M}_{\min}(\mathcal{V})$, which merges all prefixes sharing identical future continuations. Here, we combine a **formal sufficiency and subspace-capacity analysis** with large-scale controlled experiments trained exclusively with pure vanilla stochastic gradient descent (SGD; no dropout, no weight decay) to dissect how predictive RNNs allocate dimensions and memory between these two structures. Our analysis yields three sharp predictions—**minimal-DFA sufficiency and output-rank scaling**, a **linear-span capacity transition at $H = |\mathcal{Q}_{\min}|$** separating a passive fading-echo nullspace from active cross-boundary contraction, and a **trajectory-versus-snapshot readout gap**—which we test empirically across four experimental suites totaling over 2,700 trained models. First, a controlled five-vocabulary cross that independently varies $|\mathcal{Q}_{\min}|$ ($13 \to 25 \to 49$) and $|\mathcal{T}|$ ($30 \to 60 \to 120$) by $4\times$ uncovers a clean **double dissociation**: effective population dimensionality ($\mathrm{PR}$, $d_{90}$) and unit decorrelation expand strongly with minimal DFA size while remaining nearly invariant across a $4\times$ jump in trie size, whereas convergence time slows sharply with *both*. Second, sweeping hidden capacity $H$ on a fixed lexicon shows that tight capacity ($H < |\mathcal{Q}_{\min}|$) causes `1–4`-back past-letter decoding to peak early in training and then actively decay onto exact minimal-DFA oracles, while single-step direct word readout strictly lags trie-induced readout at every $H$ even as full-trajectory readout reaches `0.93–1.00`. Third, a **square $100 \times 100$ linear phase diagram** across 100 artificial prefix-free vocabularies ($|\mathcal{Q}_{\min}| \in [4, 100]$, $H \in [4, 100]$, 2,500 vanilla SGD runs) maps three distinct capacity regimes: an unsolvable bottleneck wedge ($H \lesssim 0.2\,|\mathcal{Q}_{\min}|$), an active-forgetting wedge ($H_{\text{solve}} < H < |\mathcal{Q}_{\min}|$) where same-word `1-back` remains near `1.0` while previous-word `1-back` is selectively erased to `~0.0`, and an ample-capacity echo regime across the $45^\circ$ $H = |\mathcal{Q}_{\min}|$ diagonal where effective dimensionality flattens in $H$ and scales solely with $|\mathcal{Q}_{\min}|$. Together, these results establish a unified geometric picture of predictive sequence networks: an actively maintained minimal automaton at the high-variance surface, surrounded by capacity-limited passive fading echoes in its nullspace.

---

## 1. Introduction

A central question in the theory and mechanistic interpretability of sequence models is **what state representation emerges from next-token prediction** when no latent state labels or structural boundaries are provided. Recent work has shown that Transformers trained on generative processes recover linear representations of continuous belief-state manifolds ($\varepsilon$-machines; Crutchfield & Young, 1989; Shai et al., 2024) and learn shallow shortcuts to finite-state automata (Liu et al., 2023), extending classic studies showing that simple recurrent networks internalize finite-state grammars (Cleeremans et al., 1989; Elman, 1990). Yet a fundamental representational ambiguity remains unresolved: when linear probes successfully decode *non-minimal* historical features—such as exact past symbols, unmerged prefixes, or whole-word identities—from hidden activations, does the network **actively build and allocate capacity** to a lossless history representation, or are those features merely **passive fading echoes** riding in spare dimensions alongside a compressed minimal predictive state?

Unsegmented streams of words drawn from a finite prefix-free vocabulary $\mathcal{V}$ offer an ideal analytical testbed for this question (and, as a classic motivation from cognitive science, formalize unsupervised statistical word segmentation; Saffran et al., 1996; Aslin et al., 1998; Elman, 1990). For any vocabulary $\mathcal{V}$, formal language theory provides two exact, parameter-free reference machines (**Figure 1A**):

- The **prefix tree (trie)** $\mathcal{T}(\mathcal{V})$ tracks every unique partial word $w_{1:i}$ separately, preserving complete within-word history and terminating in a unique leaf per completed word.
- The **Myhill–Nerode minimal DFA** $\mathcal{M}_{\min}(\mathcal{V})$ collapses $\mathcal{T}(\mathcal{V})$ by merging any two prefixes that share identical legal future continuations (e.g., merging distinct stems that share a suffix, and collapsing all completed words into a single word-boundary accept hub $q_{\mathrm{acc}}$).

Because $|\mathcal{T}(\mathcal{V})|$ and $|\mathcal{Q}_{\min}(\mathcal{V})|$ are tightly correlated in random vocabularies ($r = 0.95$), observational scaling alone cannot distinguish whether network dimensionality, optimization speed, and hidden-state memory are governed by the minimal predictive state space or by the unfolded lexical prefix tree.

### Contributions

We resolve this ambiguity through a unified theoretical and empirical investigation under **strictly controlled vanilla SGD** ($\eta = 0.01$, zero dropout, zero $L_2$ weight decay) across over 2,700 trained Elman RNNs:

1. **Formal sufficiency and subspace-capacity analysis (Section 2):** We establish three analytical principles linking Myhill–Nerode equivalence to RNN geometry: (i) *minimal-DFA sufficiency and output-rank scaling* (Proposition 1), (ii) a *linear-span capacity boundary at $H = |\mathcal{Q}_{\min}|$* separating an unconstrained fading-memory nullspace $\mathcal{S}_{\mathrm{DFA}}^\perp$ from forced cross-boundary contraction (Proposition 2), and (iii) an *oracle sandwich and trajectory-vs-snapshot readout inequality* (Proposition 3).
2. **Controlled DFA-vs-Trie double dissociation (Section 4.3):** Using a five-vocabulary cross that varies $|\mathcal{Q}_{\min}|$ $4\times$ at fixed $|\mathcal{T}| = 60$ and varies $|\mathcal{T}|$ $4\times$ at fixed $|\mathcal{Q}_{\min}| = 25$, we show that **effective dimensionality** ($\mathrm{PR}$, $d_{90}$) and unit decorrelation scale strongly with minimal DFA size while remaining nearly invariant to trie size, whereas **optimization time** slows sharply with *both*.
3. **Active forgetting onto minimal-DFA oracles and trajectory word coding (Section 4.4):** Sweeping hidden size $H \in [8, 128]$ at fixed lexicon shows that under tight capacity ($H < |\mathcal{Q}_{\min}|$), `1–4`-back letter decoding peaks transiently during acquisition and decays straight onto exact minimal-DFA oracles. Moreover, direct single-step word decoding strictly lags trie-induced word decoding at every $H$, whereas full-trajectory decoding reaches `0.93–1.00`.
4. **Square $100 \times 100$ linear capacity phase diagram (Section 4.5):** Across 100 artificial prefix-free vocabularies ($|\mathcal{Q}_{\min}| \in [4, 100]$, $H \in [4, 100]$, 2,500 vanilla SGD runs), we map three sharply separated capacity phases—an unsolvable bottleneck wedge ($H \lesssim 0.2\,|\mathcal{Q}_{\min}|$), an active-forgetting wedge ($H_{\text{solve}} < H < |\mathcal{Q}_{\min}|$) showing complete erasure of `prev-word 1-back` alongside intact `same-word 1-back`, and an ample-capacity echo regime across the $45^\circ$ $H = |\mathcal{Q}_{\min}|$ diagonal where effective dimensionality flattens in $H$.

---

## 2. Formal Problem Setup and Theoretical Analysis

### 2.1 Unsegmented Prefix-Free Streams, Tries, and Minimal DFAs

Let $\Sigma$ be a finite alphabet and $\mathcal{V} \subset \Sigma^+$ a finite prefix-free vocabulary. An unsegmented stream $x_1, x_2, \dots \in \Sigma^\mathbb{N}$ is generated by concatenating words $w^{(1)}, w^{(2)}, \dots \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(\mathcal{V})$ with no delimiters.

- **Prefix Tree (Trie) $\mathcal{T}(\mathcal{V})$:** The state $p_t \in \mathcal{T}(\mathcal{V})$ at timestep $t$ is the exact non-empty prefix $w_{1:i}$ of the word currently being emitted ($1 \le i \le |w|$).
- **Minimal DFA $\mathcal{M}_{\min}(\mathcal{V}) = (\mathcal{Q}_{\min}, \Sigma, \delta, q_{\mathrm{acc}})$:** Define the Myhill–Nerode equivalence relation on prefixes by $u \sim v \iff P(x_{t+1:t+k} \mid p_t = u) = P(x_{t+1:t+k} \mid p_t = v)$ for all $k \ge 1$. Quotienting $\mathcal{T}(\mathcal{V})$ by $\sim$ (obtained via Hopcroft minimization after looping every completed word back to the root) yields the unique minimal deterministic finite automaton $\mathcal{M}_{\min}(\mathcal{V})$ with state set $\mathcal{Q}_{\min}$ and deterministic canonical projection $\pi: \mathcal{T}(\mathcal{V}) \to \mathcal{Q}_{\min}$, $q_t = \pi(p_t)$. All completed words share the unique accept/boundary state $q_{\mathrm{acc}} = \pi(w)$ for all $w \in \mathcal{V}$.

We study single-layer Elman RNNs parameterized by $(W_{xh}, W_{hh}, W_{\text{out}}, \mathbf{b}_h, \mathbf{b}_y)$ with hidden dimension $H$:

$$
\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h) \in (-1, 1)^H, \qquad \hat{\mathbf{p}}_{t+1} = \mathrm{softmax}(W_{\text{out}}\mathbf{h}_t + \mathbf{b}_y),
$$

trained by truncated BPTT under pure vanilla SGD ($\eta = 0.01$, elementwise gradient clipping to $[-5, 5]$, zero dropout, zero $L_2$) to minimize next-symbol cross-entropy $\mathcal{L} = \mathbb{E}[-\log \hat{p}_{t+1}(x_{t+1})]$.

### 2.2 Three Analytical Principles

For each minimal DFA state $q \in \mathcal{Q}_{\min}$, let $\mathbf{p}^*(q) \in \Delta^{|\Sigma|-1}$ denote the true conditional next-symbol distribution $P(x_{t+1} \mid q_t = q)$, and let $\mathcal{H}^* = \mathbb{E}[H(\mathbf{p}^*(q_t))]$ be the irreducible branching entropy floor.

> **Proposition 1 (Minimal-DFA Sufficiency and Output-Rank Scaling).**
> 1. *Sufficiency:* For any prefix-free vocabulary $\mathcal{V}$, the minimal DFA state $q_t = \pi(p_t) \in \mathcal{Q}_{\min}$ is a minimal sufficient statistic of the entire history $x_{1:t}$ for all future symbols $x_{t+1:\infty}$ and hence for the next-symbol cross-entropy objective $\mathcal{L}$.
> 2. *Output-rank lower bound:* Define the centered logit matrix $L^* \in \mathbb{R}^{|\Sigma| \times |\mathcal{Q}_{\min}|}$ on the support of $\mathbf{p}^*(q)$ (with finite entries on legal transitions) and let $r_{\text{out}}$ be the minimum rank of a linear readout $W_{\text{out}}\mathbf{h}(q) + \mathbf{b}_y$ matching $\mathbf{p}^*(q)$ up to $\varepsilon$-KL error across all $q \in \mathcal{Q}_{\min}$. Any RNN achieving $\mathcal{L} \le \mathcal{H}^* + \varepsilon$ must satisfy
>    $$H \;\ge\; \mathrm{rank}(W_{\text{out}}) \;\ge\; r_{\text{out}},$$
>    where $r_{\text{out}}$ depends solely on $\mathcal{M}_{\min}(\mathcal{V})$ (specifically $r_{\text{out}} \le \min(|\mathcal{Q}_{\min}| - 1, |\Sigma| - 1)$) and is strictly invariant to any expansion of $|\mathcal{T}(\mathcal{V})|$ that preserves $\mathcal{M}_{\min}(\mathcal{V})$.
> 3. *Zero output-loss gradient on merged prefixes:* If two distinct prefixes $u \neq v$ satisfy $\pi(u) = \pi(v) = q$ and the network matches $\mathbf{p}^*(q)$ on both, then $\nabla_{\mathbf{h}_t} \mathcal{L}_{\text{out}} = W_{\text{out}}^\top(\hat{\mathbf{p}}_{t+1} - \mathbf{e}_{x_{t+1}})$ has identical expectation at $u$ and $v$, exerting zero direct objective pressure to separate $\mathbf{h}(u)$ from $\mathbf{h}(v)$.

*Proof sketch.* (1) follows immediately from the Myhill–Nerode definition and i.i.d. word concatenation across $q_{\mathrm{acc}}$: future distributions depend on $x_{1:t}$ solely through $q_t$, and any further merger conflates states with distinct next-symbol distributions, strictly increasing $\mathcal{L}$ by the Gibbs inequality. (2) follows because $\mathrm{softmax}(W_{\text{out}}\mathbf{h}_t + \mathbf{b}_y)$ maps $\mathbb{R}^H$ through an affine subspace of dimension $\mathrm{rank}(W_{\text{out}}) \le \min(H, |\Sigma| - 1)$; matching $|\mathcal{Q}_{\min}|$ distinct target distributions whose centered log-odds span dimension $r_{\text{out}}$ requires $\mathrm{rank}(W_{\text{out}}) \ge r_{\text{out}}$. (3) follows directly from taking expectations of the softmax cross-entropy gradient over $x_{t+1} \sim \mathbf{p}^*(q)$. $\square$

**Implication.** Proposition 1 immediately explains two empirical laws: (a) **solvability capacity is strongly sublinear** ($H_{\text{solve}} \ll |\mathcal{Q}_{\min}|$), because nonlinear $\tanh$ transitions can implement $|\mathcal{Q}_{\min}|$ distinct states inside an $H$-dimensional space as long as $H \ge r_{\text{out}}$; and (b) **active population dimensionality** is driven by $|\mathcal{Q}_{\min}|$, remaining invariant when $|\mathcal{T}|$ is quadrupled at fixed $|\mathcal{Q}_{\min}|$ (**Section 4.3**).

---

> **Proposition 2 (Linear-Span Capacity Bound and the $H = |\mathcal{Q}_{\min}|$ Forgetting Boundary).**
> Let $\bar{\mathbf{h}}(q) = \mathbb{E}[\mathbf{h}_t \mid q_t = q] \in \mathbb{R}^H$ be the mean hidden state of minimal DFA state $q \in \mathcal{Q}_{\min}$, and let $\mathcal{S}_{\mathrm{DFA}} = \mathrm{span}\{\bar{\mathbf{h}}(q) : q \in \mathcal{Q}_{\min}\}$ with orthogonal complement $\mathcal{S}_{\mathrm{DFA}}^\perp$. Consider a perturbation $\boldsymbol{\delta}_t = \mathbf{h}_t - \bar{\mathbf{h}}(q_t)$ carrying history not determined by $q_t$ (such as the previous word's final letter immediately after $q_{\mathrm{acc}}$). To first order around the state trajectory, $\boldsymbol{\delta}_t$ evolves via the local Jacobian $J_t = \mathrm{diag}(1 - \mathbf{h}_t^2)\, W_{hh}$:
> $$\boldsymbol{\delta}_t \approx J_t \boldsymbol{\delta}_{t-1}, \qquad \Delta \mathcal{L}_t \approx \frac{1}{2}\, \boldsymbol{\delta}_t^\top W_{\text{out}}^\top \Sigma_{\mathbf{p}^*(q_t)} W_{\text{out}}\, \boldsymbol{\delta}_t,$$
> where $\Sigma_{\mathbf{p}} = \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top \succeq 0$ is the Fisher/Hessian matrix of softmax cross-entropy.
>
> 1. *Ample-capacity echo regime ($H > |\mathcal{Q}_{\min}|$):* Because $\dim(\mathcal{S}_{\mathrm{DFA}}) \le |\mathcal{Q}_{\min}| < H$, there exists a nontrivial **predictive-null subspace** $\mathcal{S}_{\mathrm{DFA}}^\perp$ of dimension at least $H - |\mathcal{Q}_{\min}| > 0$. Components of $\boldsymbol{\delta}_t$ lying in $\ker(W_{\text{out}}) \cap \mathcal{S}_{\mathrm{DFA}}^\perp$ incur zero immediate cross-entropy penalty ($\Delta \mathcal{L}_t = 0$) and experience no direct restoring gradient, persisting as **passive fading echoes** whose horizon is set by the spectral radius of $J_t|_{\mathcal{S}_{\mathrm{DFA}}^\perp}$.
> 2. *Tight-capacity active-forgetting regime ($H_{\text{solve}} < H < |\mathcal{Q}_{\min}|$):* When $H < |\mathcal{Q}_{\min}|$, the $|\mathcal{Q}_{\min}|$ state prototypes cannot be linearly independent and generically span all of $\mathbb{R}^H$, leaving $\dim(\mathcal{S}_{\mathrm{DFA}}^\perp) = 0$. Any unmerged prefix or previous-word carryover $\boldsymbol{\delta}_t$ at the boundary hub $q_{\mathrm{acc}}$ now overlaps active predictive directions ($\mathrm{row}(W_{\text{out}})$ and subsequent transition Jacobians), incurring $\Delta \mathcal{L}_t > 0$. Minimizing $\mathcal{L}$ under SGD therefore actively **contracts** $J_t$ along cross-boundary echo directions—selectively erasing previous-word history while preserving the active DFA transitions required for same-word prediction.

**Implication.** Proposition 2 predicts the exact geometry of the two-dimensional $(|\mathcal{Q}_{\min}|, H)$ phase plane (**Section 4.5**): **two distinct boundaries**—a sublinear solvability boundary $H_{\text{solve}} \ll |\mathcal{Q}_{\min}|$ (Proposition 1) and a **linear $45^\circ$ capacity boundary at $H = |\mathcal{Q}_{\min}|$** (Proposition 2)—trapping an **active-forgetting wedge** ($H_{\text{solve}} < H < |\mathcal{Q}_{\min}|$) in between.

---

> **Proposition 3 (Two-Sided Oracle Sandwich and Trajectory-vs-Snapshot Readout).**
> For any target random variable $Y_t$ measurable from the current word (e.g., past letter $x_{t-k}$ or current word identity $w_t$), define the **DFA-state oracle** $A_{\mathrm{DFA}}(Y) = \sup_f \mathrm{Acc}(f(q_t), Y_t)$ and the **trie-state oracle** $A_{\mathrm{trie}}(Y) = \sup_f \mathrm{Acc}(f(p_t), Y_t)$.
> 1. *Oracle sandwich:* Since $q_t = \pi(p_t)$ is a deterministic function of $p_t$, $A_{\mathrm{DFA}}(Y) \le A_{\mathrm{trie}}(Y)$ always. For a network that faithfully implements $\mathcal{M}_{\min}$ without cross-boundary carryover, Bayes-optimal readout from $\mathbf{h}_t$ is sandwiched between $A_{\mathrm{DFA}}(Y)$ (tight capacity, $\boldsymbol{\delta}_t \to 0$) and $A_{\mathrm{trie}}(Y)$ (ample capacity, fading echo retains prefix $p_t$).
> 2. *Trajectory vs. single-step word decoding:* Because each word $w \in \mathcal{V}$ traverses $|w|$ distinct minimal-DFA states returning to the shared boundary hub $q_{\mathrm{acc}}$, the class $\{ \mathbf{h}_t : w_t = w \}$ is a non-convex multi-modal union of $|w|$ clusters scattered across $\mathcal{S}_{\mathrm{DFA}}$. Consequently, a single-step linear classifier $\mathbf{h}_t \to w_t$ strictly suffers from state-merging and geometric non-separability compared to both two-stage trie-induced marginalization ($\arg\max_w \sum_p P(w\mid p)\, P_{\text{net}}(p\mid \mathbf{h}_t)$) and full-trajectory linear decoding ($[\mathbf{h}_1, \dots, \mathbf{h}_{|w|}] \to w$), which resolves the unique DFA path of $w$ even when $H \ll |\mathcal{Q}_{\min}|$.

---

## 3. Experimental Setup

To test Propositions 1–3 systematically across real-English and controlled artificial lexicons, we trained four experimental suites using the **exact same architecture and pure vanilla SGD protocol** ($\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h)$, weights $\sim \mathcal{N}(0, 0.01^2)$, zero biases, $\eta = 0.01$, gradient clip $[-5, 5]$, zero dropout, zero $L_2$ weight decay):

1. **Diagnostic 7-word English lexicon (`seven_word_c3_demo_ns`; $|\mathcal{Q}_{\min}| = 9$, $|\mathcal{T}| = 23$):** `ate, cat, hat, plate, plum, slate, slum` ($H = 50$, 6 independent-corpus seeds, BPTT window $T = 20$). Probes online minimal-DFA activations, surface geometry, closed-loop trajectories, and deeper prefix readouts (**Figures 1–3**).
2. **50 mixed-length English vocabularies (`mixed_vocab_dfa_sgd`; $|\mathcal{Q}_{\min}| \in [4, 49]$, $|\mathcal{T}| \in [3, 96]$, $r = 0.95$):** Random subsets of 1–25 words (lengths 3–6) from an 80-word English bank ($H = 100$, $T = 20$). Maps observational scaling of convergence time, dimensionality, unit decorrelation, and orthogonal state packing (**Figure 4, Appendix C**).
3. **Controlled 5-vocabulary real-English cross (`dfa_vs_trie_cross_sgd_ns`):** Five 5-letter English vocabularies forming an exact $1\times / 2\times / 4\times$ cross:
   - *DFA arm (fixed $|\mathcal{T}| = 60$, $N = 12$ words, matched entropy $0.717$ bits/char):* `dfa13_trie60`, `dfa25_trie60`, `dfa49_trie60`.
   - *Trie arm (fixed $|\mathcal{Q}_{\min}| = 25$, matched alphabet $19\text{–}20$):* `dfa25_trie30` (6 words), `dfa25_trie60` (12 words), `dfa25_trie120` (27 words).
   Trained across 5 independent-corpus seeds each at $H \in \{32, 100\}$ (**Figure 5, Appendix B**), plus a pure hidden-size capacity sweep on the central lexicon `dfa25_trie60` across $H \in \{8, 12, 16, 24, 32, 48, 64, 96, 128\}$ (6 seeds/condition, fixed 16,000 steps, 24 log-spaced snapshots; **Figure 6**).
4. **Square $100 \times 100$ linear capacity sweep (`sgd_2d_100x100_4rep`):** 100 artificial prefix-free mixed-length vocabularies (lengths 4–6 over a 20-letter alphabet; 4 distinct vocabularies per minimal DFA size $|\mathcal{Q}_{\min}| \in \{4, 8, \dots, 100\}$, 25 linear rows) $\times$ 25 linear hidden sizes ($H \in \{4, 8, \dots, 100\}$, step 4) = **2,500 vanilla SGD runs** ($T = 16$, 25,000 steps, 12 log-spaced snapshots, free-generation checks every 500 steps; **Figure 7**).

**Evaluation metrics.** Free-generation **word accuracy** is the fraction of characters in closed-loop rollouts parseable into valid words in $\mathcal{V}^*$ (convergence criterion: $\le 3\%$ word error). Population geometry is quantified via **participation ratio** $\mathrm{PR} = (\sum_i \lambda_i)^2 / \sum_i \lambda_i^2$, $d_{90}$ (PCs for 90% variance), mean absolute pairwise unit correlation $\langle\lvert r\rvert\rangle$, and within- vs. between-DFA cosine similarity across distinct prefixes. Linear decoding uses stratified 3-fold $L_2$-regularized logistic regression, reporting chance-corrected accuracy $\mathrm{Acc}_{\text{cc}} = (\mathrm{Acc} - 1/K)/(1 - 1/K)$ alongside exact one-hot minimal-DFA oracles.

---

## 4. Empirical Results

### 4.1 Surface Minimal-DFA Geometry vs. Deeper Fading Prefix Echoes

On the 7-word lexicon (`DFA = 9`, `Trie = 23`, $H = 50$), vanilla SGD drives validation cross-entropy to the branching floor (`0.53` nats/char), reduces word error below 3% (`2.0%` on seed 1 in 825 steps), and brings generated word frequencies close to uniform ($\mathrm{TV}(P_{\text{gen}}, U) = 4.5\%$; **Figure 1C**).

![Prefix tree and minimal DFA of the seven-word lexicon, Elman RNN and BPTT training setup, and unsupervised acquisition](../figures/demo/fig01_dfa_rnn_learning_c3_v3.jpg)

**Figure 1.** Formal contrast and training setup on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`). **A:** Unfolded prefix tree (trie; 23 prefixes, left) alongside its color-matched Myhill–Nerode minimal DFA (9 states, right), illustrating suffix merging and the shared word-boundary accept hub. **B:** Elman RNN architecture and truncated BPTT next-character objective. **C:** Validation cross-entropy, out-of-vocabulary word error, and total-variation distance $\mathrm{TV}(P_{\text{gen}}, U)$ over vanilla SGD training ($H = 50$, seed 1), with pre- vs. post-training free-generation excerpts.

Aligning hidden-unit activations column-for-column above next-character probability distributions (**Figure 2**) shows how the network implements prediction online relative to $\mathcal{M}_{\min}$: inside deterministic stems probabilities lock near `1.0`, at branching prefixes (`pl`, `sl`) probability splits 50/50 between `a` and `u`, and at every word completion probability spreads uniformly across all valid word-starting letters (**Figure 2A**). Averaging activations across all 23 unique partial words reveals crisp blocks aligned directly to minimal-DFA equivalence classes and the shared word-boundary accept hub (**Figure 2B**).

![Full-width sequential and prefix-condensed hidden activations and next-character predictions on the seven-word lexicon](../figures/demo/fig02_dfa_act_prob_c3_v5.jpg)

**Figure 2.** Aligned hidden-unit activity and next-character predictions on the 7-word diagnostic lexicon ($H = 50$, seed 1, vanilla SGD). **A:** Sequential stream excerpt aligned column-for-column above $P(x_{t+1}\mid x_{1:t})$ (tick color = minimal DFA state from **Figure 1A**). **B:** Prefix-condensed activations averaged across all 23 unique partial words above matching averaged predictions, revealing crisp minimal-DFA blocks and the shared 7-word boundary probability band.

Inspecting hidden states across all 23 prefixes (**Figure 3**) reveals the predicted surface-vs-nullspace split:

- **High-variance surface ($\mathcal{S}_{\mathrm{DFA}}$):** Distinct prefixes sharing a minimal DFA state form crisp positive correlation blocks (**Figure 3A**; within-DFA cosine = `0.89` vs. between-state = `-0.12`; **Figure 3D**) and clean islands in 2D PCA (`63.8%` variance; **Figure 3B**). Closed-loop rollouts trace reproducible word loops anchored to the shared accept hub (`same-word trajectory cosine = 0.99 ± 0.01` vs. `different-word = 0.59 ± 0.21`; **Figure 3C**), and linear DFA decoding saturates at `1.00` in **3 PCs** (**Figure 3E**).
- **Predictive-null subspace ($\mathcal{S}_{\mathrm{DFA}}^\perp$, PCs 4–50):** Because $H = 50 > |\mathcal{Q}_{\min}| = 9$, exact prefix repeats align even more tightly than distinct merged prefixes (`0.99` vs. `0.89`; **Figure 3D**), and full-population linear decoding of the unmerged trie climbs above its `0.40` DFA oracle to **`0.64`** (**Figure 3E**).

![Prefix correlation matrix, surface minimal-DFA geometry, closed-loop trajectories, cosine alignment, and condensed decoding on the 7-word diagnostic lexicon](../figures/demo/fig03_pca_and_decoding_c3_v6.jpg)

**Figure 3.** Surface minimal-DFA organization versus deeper prefix echoes on the 7-word lexicon ($H = 50$, seed 1). **A:** Prefix-by-prefix Pearson correlation matrix (ticks colored by minimal DFA state). **B:** 2D PCA of all 23 averaged prefix states (`PC1: 34.1%`, `PC2: 29.7%`). **C:** 160-step closed-loop rollout in the same PCA plane (dark teal = accept hub; inset = full-space trajectory cosine similarity). **D:** Pairwise cosine alignment for exact prefix repeats vs. distinct prefixes sharing a minimal DFA state. **E:** Chance-corrected linear decoding of minimal DFA (blue) vs. trie state (indigo) from top-$k$ PCs (solid) and random $k$-unit subsets (dashed ± s.d.; dotted = `0.40` DFA-only trie oracle).

---

### 4.2 Observational Scaling Across 50 Mixed-Length English Vocabularies

Across 50 random mixed-length English vocabularies ($|\mathcal{Q}_{\min}| \in [4, 49]$, $H = 100$; **Figure 4**), convergence time ($\log_{10}$ steps vs. $|\mathcal{Q}_{\min}|$, $R^2 = 0.95$; **Figure 4A–C**), PCA spectral flattening (**Figure 4D**), unit decorrelation ($\langle\lvert r\rvert\rangle$: `0.63 → 0.18`, linear $R^2 = 0.80$; **Figure 4E, G**), and near-orthogonal state packing (`between-DFA` cosine rising linearly from `-0.40` toward `+0.03`, $R^2 = 0.53$, while `within-DFA` stays high at `0.65–0.88`, $R^2 = 0.36$; **Figure 4F**) all scale smoothly with automaton complexity. However, because $|\mathcal{Q}_{\min}|$ and $|\mathcal{T}|$ covary at $r = 0.95$ in random draws (partial $r = +0.50, p = 2.0 \times 10^{-4}$ for DFA vs. $+0.21, p = 0.14$ for trie on $\log_{10}$ steps), separating their causal roles requires a controlled cross.

![Scaling of acquisition curves, dimensionality, activation rasters, minimal-DFA cosine geometry, and unit decorrelation across 50 mixed vocabularies](../figures/compare/fig_mixed_scaling_and_geom_v9.jpg)

**Figure 4.** Observational scaling across 50 mixed-length English vocabularies ($H = 100$, seed 1, vanilla SGD). **A:** $\log_{10}$ training steps to $\le 3\%$ word error vs. minimal DFA size ($R^2 = 0.95$). **B–C:** Validation CE and word-error trajectories colored by DFA size. **D:** Closed-loop PCA variance spectra. **E:** Representative 100-step hidden-unit rasters (`DFA = 4` to `49`). **F:** Within-DFA ($R^2 = 0.36$), between-DFA ($R^2 = 0.53$), and $\Delta\cos$ ($R^2 = 0.59$) cosine geometry with linear fits. **G:** Mean absolute pairwise unit correlation $\langle\lvert r\rvert\rangle$ vs. DFA size (linear fit, $R^2 = 0.80$).

---

### 4.3 Controlled DFA-vs-Trie Cross: Double Dissociation of Dimensionality and Learning Speed

Testing Proposition 1 directly on the controlled five-vocabulary real-English cross (**Figure 5** at $H = 100$; full $H = 32$ replication in **Appendix B**, 5/5 seeds converging on every lexicon) yields a sharp **double dissociation**:

1. **Effective dimensionality and unit decorrelation scale with $|\mathcal{Q}_{\min}|$, not $|\mathcal{T}|$ (Figure 5B–C):**
   - Quadrupling $|\mathcal{T}|$ (`30 → 60 → 120`, 6 to 27 words) at fixed $|\mathcal{Q}_{\min}| = 25$ leaves cumulative PCA spectra tightly clustered (**Figure 5C**, bottom): at $H = 32$, spectra superimpose identically ($\mathrm{PR} = 6.6 \to 5.5 \to 5.3$, $d_{90} = 8.2 \to 7.2 \to 7.6$, $\langle\lvert r\rvert\rangle = 0.29 \to 0.33 \to 0.32$); at $H = 100$, $\mathrm{PR}$ shifts only modestly (`7.0 → 6.4 → 8.3`).
   - Quadrupling $|\mathcal{Q}_{\min}|$ (`13 → 25 → 49`) at fixed $|\mathcal{T}| = 60$ (identical word count, length, and entropy/char) roughly **doubles** effective dimensionality ($\mathrm{PR} = 5.9 \to 6.4 \to 9.8$, $d_{90} = 7.8 \to 8.0 \to 15.2$ at $H = 100$; $\mathrm{PR} = 4.6 \to 5.5 \to 9.0$, $d_{90} = 6.4 \to 7.2 \to 12.4$ at $H = 32$) and strongly decorrelates units ($\langle\lvert r\rvert\rangle$: `0.28 → 0.22` at $H = 100$; `0.34 → 0.24` at $H = 32$).
   - Across training snapshots (**Figure 5B**), $\mathrm{PR}$ first compresses from initialization down to `~3–4` dimensions and then expands to the exact subspace dimension required by $|\mathcal{Q}_{\min}|$.
2. **Optimization speed slows sharply with *both* $|\mathcal{Q}_{\min}|$ and $|\mathcal{T}|$ (Figure 5A):** Convergence slows **2.2×** with DFA (`1,840 → 4,010` steps at $H = 100$; **2.8×** at $H = 32$) and **3.9×** with trie / word count (`1,790 → 6,970` steps at $H = 100$; **2.4×** at $H = 32$). Larger DFAs require carving out more orthogonal predictive states, whereas larger tries at fixed DFA require routing more distinct word-initial paths into the same 25 states without recruiting extra dimensions.
3. **Surface vs. deeper PCs (Figure 5D):** Minimal DFA saturates at `1.00` within `3–5` PCs across all five vocabularies, while trie decoding remains well below `1.0` (`0.68–0.85` at $H = 100$; dropping to `0.54–0.77` at $H = 32$).

![Controlled real-English cross at H=100 showing learning curves, dimensionality over training, PCA spectrum, and surface vs deeper PCs](../figures/compare/fig_dfa_vs_trie_cross_h100.jpg)

**Figure 5.** Controlled 5-vocabulary real-English cross disentangling $|\mathcal{Q}_{\min}|$ from $|\mathcal{T}|$ ($H = 100$, mean ± s.e.m. across 5 vanilla SGD seeds). **Top row:** Varying $|\mathcal{Q}_{\min}|$ (`13 → 25 → 49`) at fixed $|\mathcal{T}| = 60$ ($N = 12$ words, fixed entropy/char). **Bottom row:** Varying $|\mathcal{T}|$ (`30 → 60 → 120`) at fixed $|\mathcal{Q}_{\min}| = 25$. **A:** Word-accuracy learning curves (dashed = 97% criterion). **B:** Effective dimensionality ($\mathrm{PR}$) across training snapshots. **C:** Cumulative PCA variance spectra (dashed = 90%; legend = mean $\mathrm{PR}$ and $\langle\lvert r\rvert\rangle$). **D:** Top-$k$ PC linear decoding of minimal DFA (solid) vs. trie (dashed).

---

### 4.4 Capacity-Driven Active Forgetting and Trajectory Word Readout

Holding `dfa25_trie60` fixed ($|\mathcal{Q}_{\min}| = 25$, $|\mathcal{T}| = 60$) and sweeping hidden capacity $H \in [8, 128]$ (6 seeds/condition, fixed 16,000 steps; **Figure 6**) directly tests Propositions 2 and 3:

- **Transient overshoot and active collapse onto exact DFA oracles at tight capacity (Figure 6A–B):** Exact minimal-DFA oracles for `1`, `2`, `3`, and `4` letters back are `0.58`, `0.42`, `0.30`, and `0.22` (horizontal dashed lines). At tight capacity ($H = 12 < 25$, **Figure 6A**), all four lookbacks peak early (`0.89`, `0.81`, `0.63`, `0.48`) and then **actively decay down onto their exact DFA oracles** (`0.66`, `0.48`, `0.34`, `0.24`), while `trie state` peels down to `0.58` even as `DFA state` hits `1.00` and word accuracy reaches `99%`. At ample capacity ($H = 128 > 25$, **Figure 6B**), all four lookbacks persist permanently above their DFA oracles (`0.98`, `0.91`, `0.79`, `0.66`) in the nullspace $\mathcal{S}_{\mathrm{DFA}}^\perp$.
- **Post-peak decay collapses above $H = |\mathcal{Q}_{\min}|$ (Figure 6C):** Across $H = 8\text{–}128$, post-peak decay (`peak − final`) stays large (`0.20–0.35`) across all four lookbacks whenever $H < 25$ and drops sharply once $H$ crosses $|\mathcal{Q}_{\min}| = 25$ (`1 back → 0.00`, `2 back → 0.03` at $H = 128$).
- **Words are trajectories, not single-step linear clusters (Figure 6D):** Confirming Proposition 3(2), full 5-step trajectory decoding ($[\mathbf{h}_1, \dots, \mathbf{h}_5] \to w$, black) achieves `0.93–1.00` across *every* capacity $H \in [8, 128]$. In contrast, direct single-step linear word decoding ($\mathbf{h}_t \to w$, blue) strictly lags two-stage trie-induced decoding (dashed pink) at every $H$ (`0.36` vs. `0.59` at $H = 8$, below even the `0.43` single-step DFA baseline; `0.83` vs. `0.88` at $H = 128$).

![2x2 Figure 6 showing pure H-sweep on DFA 25 mixed English vocab: A-B learning trajectories with 1-4 back and DFA oracles, C post-peak decay vs H, and D word-identity decoding via full trajectory vs single step](../figures/compare/fig06_capacity_forgetting_and_word_readout.jpg)

**Figure 6.** Pure hidden-size capacity sweep ($H = 8\text{–}128$) on `dfa25_trie60` ($|\mathcal{Q}_{\min}| = 25$, $|\mathcal{T}| = 60$; 6 vanilla SGD seeds, mean ± s.e.m.). **A–B:** Decoding of minimal DFA (red), trie (pink), `1–4` letters back (light green to blue) with matching-color DFA oracles (dashed), word accuracy (dashed black), and inverted val CE (dotted orange, right axis) at tight ($H = 12$, **A**) vs. ample ($H = 128$, **B**) capacity. **C:** Post-peak decay (`peak − final`) for `1–4` letters back vs. $H$ (dotted = `DFA = 25`). **D:** Word-identity readout comparing full 5-step trajectory (black) vs. single-step trie-induced (dashed pink), direct (blue), and DFA-induced (dotted red) decoders.

---

### 4.5 Square $100 \times 100$ Linear Capacity Phase Diagram Across 2,500 Vanilla SGD Runs

To test Propositions 1 and 2 across an order of magnitude without arbitrary threshold choices, we mapped the square linear $(|\mathcal{Q}_{\min}|, H) \in [4, 100]^2$ plane across 100 artificial prefix-free vocabularies (4 replicates/cell = 2,500 vanilla SGD runs, 25,000 steps; **Figure 7**):

1. **Sublinear solvability boundary & optimization-time gradient (Figure 7A):** Free generation fails only along a narrow upper-left grey `unsolved` wedge ($H_{\text{solve}} \lesssim 0.2\,|\mathcal{Q}_{\min}|$, reaching $H \approx 20$ at $|\mathcal{Q}_{\min}| = 100$), confirming Proposition 1's sublinear solvability bound. Across the solvable plane, $\log_{10}$ iterations to $\le 3\%$ word error climb smoothly with $|\mathcal{Q}_{\min}|$ (`~500` to `~20,000` steps) while accelerating with $H$.
2. **Active-forgetting wedge bounded by $H = |\mathcal{Q}_{\min}|$ (Figure 7B):** Post-peak `1-back` decay (`peak − final`) forms a sharp glowing triangular wedge filling the solved region above the diagonal ($H_{\text{solve}} < H < |\mathcal{Q}_{\min}|$) and drops to `0.00` across the **$45^\circ$ $H = |\mathcal{Q}_{\min}|$ diagonal**, matching Proposition 2's nullspace transition.
3. **Effective dimensionality flattens in $H$ across $H = |\mathcal{Q}_{\min}|$ (Figure 7C):** $\mathrm{PR}$ is capacity-limited along the left edge, then flattens horizontally in $H$ across $H = |\mathcal{Q}_{\min}|$ and scales vertically solely with minimal DFA size (`PR ≈ 2 → 22`).
4. **Selective cross-boundary erasure: `Same-word` vs. `Prev-word 1-back` (Figure 7D–E):** Plotted side-by-side on the exact same raw `0–1` decoding scale, **same-word `1-back`** (**Figure 7D**) stays locked at `0.95–1.00` across the entire solvable plane—even deep inside $H < |\mathcal{Q}_{\min}|$—whereas **previous-word `1-back`** (**Figure 7E**) is selectively erased to `~0.00` throughout that exact tight-capacity wedge before jumping sharply to `0.95–1.00` across $H = |\mathcal{Q}_{\min}|$. Raw **trie decoding** (**Figure 7F**) similarly compresses at tight $H$ and saturates at `1.00` below the diagonal.

![Square 100x100 linear 2D capacity phase diagram across minimal DFA size 4 to 100 and hidden size H 4 to 100](../figures/compare/fig_dfa_h_capacity_phase.jpg)

**Figure 7.** Square $100 \times 100$ linear 2D capacity phase diagram across 100 artificial prefix-free mixed-length vocabularies (4 distinct vocabularies per minimal DFA size `4–100`, step 4) and 25 hidden sizes (`H = 4–100`, step 4; 2,500 vanilla SGD runs, 25,000 steps; dashed = $45^\circ$ $H = |\mathcal{Q}_{\min}|$). **A:** $\log_{10}$ training iterations to solve ($\le 3\%$ word error; grey = unsolved). **B:** Post-peak `1-back` memory decay (`peak − final`). **C:** Effective dimensionality (participation ratio `PR`). **D–E:** Raw chance-corrected `1-back` decoding (`0–1`) split into **same-word** (**D**) versus **previous-word** (**E**), directly visualizing selective cross-boundary erasure throughout $H < |\mathcal{Q}_{\min}|$. **F:** Raw trie-state decoding (`0–1`).

---

## 5. Related Work, Discussion, and Limitations

**Automata, belief states, and probing in sequence models.** Classic work demonstrated that simple recurrent networks internalize finite-state machines (Cleeremans et al., 1989; Elman, 1990), and predictive-state / $\varepsilon$-machine theory formalizes minimal causal states as the optimal compression of history for future prediction (Crutchfield & Young, 1989; Littman et al., 2001). Recent mechanistic interpretability studies have shown that Transformers represent continuous belief-state geometry in their residual stream (Shai et al., 2024) and learn shortcut solutions to finite automata (Liu et al., 2023). Our results complement this literature with a sharp **capacity-dependent representational warning for linear probing**: because $H > |\mathcal{Q}_{\min}|$ opens a large predictive-null subspace $\mathcal{S}_{\mathrm{DFA}}^\perp$, linear probes can read out non-minimal historical variables (unmerged prefixes, previous-word tokens, even single-step lexical labels on short words) with high accuracy even when the network allocates active dimensionality solely to the minimal DFA. Jointly benchmarking probes against the **minimal-DFA oracle**, the **trie oracle**, and a **capacity sweep across $H = |\mathcal{Q}_{\min}|$** cleanly separates active predictive state from passive fading echoes.

**Biological and cognitive connections.** Although our analysis is grounded in formal automata and neural population geometry, unsegmented prefix-free streams also model unsupervised statistical word segmentation in humans (Saffran et al., 1996; Aslin et al., 1998; Frank et al., 2010), where transitional-probability accounts and explicit lexical-chunking models have long competed. Our findings suggest a third mechanistic synthesis: predictive recurrent circuits actively build an orthogonalized minimal state machine—closely echoing recent hippocampal recordings showing population decorrelation into orthogonalized state machines during sequence learning (Sun et al., 2025)—while retaining short-lived prefix echoes below the surface when capacity permits.

**Limitations and future work.** First, we restricted attention to single-layer vanilla Elman RNNs trained with vanilla SGD to keep the Jacobian and subspace analysis transparent; extending our controlled DFA-vs-Trie cross and $(|\mathcal{Q}_{\min}|, H)$ phase diagram to gated architectures (GRU/LSTM) and causal Transformers is an immediate next step to determine how gating and explicit attention shift the active-forgetting boundary. Second, our vocabularies are discrete, noiseless, and uniform; introducing acoustic noise or Zipfian frequencies naturally generalizes minimal DFAs to continuous belief-state manifolds. Third, Proposition 2 characterizes the linear-span boundary $H = |\mathcal{Q}_{\min}|$ via local Jacobians; deriving a tight non-asymptotic analytical formula for the sublinear solvability curve $H_{\text{solve}}(|\mathcal{Q}_{\min}|) \approx 0.2\,|\mathcal{Q}_{\min}|$ remains an open theoretical problem.

---

## References

Aslin, R. N., Saffran, J. R., & Newport, E. L. (1998). Computation of conditional probability statistics by 8-month-old infants. *Psychological Science*, 9(4), 321–324.

Barak, O. (2017). Recurrent neural networks as versatile tools of neuroscience research. *Current Opinion in Neurobiology*, 46, 1–6.

Cleeremans, A., Servan-Schreiber, D., & McClelland, J. L. (1989). Finite state automata and simple recurrent networks. *Neural Computation*, 1(3), 372–381.

Crutchfield, J. P., & Young, K. (1989). Inferring statistical complexity. *Physical Review Letters*, 63(2), 105–108.

Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.

Frank, M. C., Goldwater, S., Griffiths, T. L., & Tenenbaum, J. B. (2010). Modeling human performance in statistical word segmentation. *Cognition*, 117(2), 107–125.

Littman, M. L., Sutton, R. S., & Singh, S. (2001). Predictive representations of state. *Advances in Neural Information Processing Systems (NeurIPS)*, 14.

Liu, B., Ash, J. T., Goel, S., Krishnamurthy, A., & Zhang, C. (2023). Transformers learn shortcuts to automata. *International Conference on Learning Representations (ICLR)*.

Saffran, J. R., Aslin, R. N., & Newport, E. L. (1996). Statistical learning by 8-month-old infants. *Science*, 274(5294), 1926–1928.

Shai, A. S., Marzen, S. E., Teixeira, L., Oldenziel, A. G., & Riechers, P. M. (2024). Transformers represent belief state geometry in their residual stream. *Advances in Neural Information Processing Systems (NeurIPS)*, 37.

Sun, W., Winnubst, J., Natrajan, M., Lai, C., Kajikawa, K., Bast, A., Michaelos, M., Gattoni, R., Stringer, C., Flickinger, D., Fitzgerald, J. E., & Spruston, N. (2025). Learning produces an orthogonalized state machine in the hippocampus. *Nature*, 640(8057), 165–175.

Sussillo, D., & Barak, O. (2013). Opening the black box: Low-dimensional dynamics in high-dimensional recurrent neural networks. *Neural Computation*, 25(3), 626–649.

Vyas, S., Golub, M. D., Sussillo, D., & Shenoy, K. V. (2020). Computation through neural population dynamics. *Annual Review of Neuroscience*, 43, 249–275.

---

## Appendix

### Appendix A. Detailed Proofs and Remarks for Propositions 1–3

**Remark on Proposition 1 (Non-Linear State Packing vs. Output Rank).** For any target minimal DFA with $|\mathcal{Q}_{\min}|$ states, a linear recurrent system $\mathbf{h}_t = W_{hh}\mathbf{h}_{t-1} + W_{xh}\mathbf{x}_t$ requires $H \ge |\mathcal{Q}_{\min}|$ in general to realize arbitrary finite-state transition graphs, whereas a nonlinear $\tanh$ Elman RNN can pack $|\mathcal{Q}_{\min}|$ distinct stable points into $H \ll |\mathcal{Q}_{\min}|$ dimensions provided the readout $W_{\text{out}}\mathbf{h}(q) + \mathbf{b}_y$ can still match the conditional next-symbol log-odds $\log \mathbf{p}^*(q)$. Because $|\Sigma| \le 20$ in our sweeps, $r_{\text{out}} \le |\Sigma| - 1$, consistent with the observed sublinear solvability boundary $H_{\text{solve}} \lesssim 0.2\,|\mathcal{Q}_{\min}|$ in **Figure 7A**.

**Remark on Proposition 2 (Exact Mechanism of Cross-Boundary Contraction).** At word completion ($q_t = q_{\mathrm{acc}}$), all $|\mathcal{V}|$ completed words must emit the *exact same* uniform distribution over word-starting letters $\mathbf{p}^*(q_{\mathrm{acc}})$, and every subsequent word must transition identically regardless of the previous word. Writing $\mathbf{h}_t = \bar{\mathbf{h}}(q_{\mathrm{acc}}) + \boldsymbol{\delta}_t$ where $\boldsymbol{\delta}_t$ encodes the previous word's final letter, the expected excess cross-entropy at $q_{\mathrm{acc}}$ expands as $\Delta\mathcal{L}_t = \frac{1}{2}\mathbb{E}[\boldsymbol{\delta}_t^\top H_{\text{out}} \boldsymbol{\delta}_t] + O(\|\boldsymbol{\delta}_t\|^3)$ with $H_{\text{out}} = W_{\text{out}}^\top \Sigma_{\mathbf{p}^*(q_{\mathrm{acc}})} W_{\text{out}}$. When $H > |\mathcal{Q}_{\min}|$, SGD can align $\mathrm{row}(W_{\text{out}})$ inside $\mathcal{S}_{\mathrm{DFA}}$ so that $\boldsymbol{\delta}_t \in \ker(W_{\text{out}}) \cap \mathcal{S}_{\mathrm{DFA}}^\perp$ incurs zero loss at step $t$ (and recursively across subsequent steps if $J_{t+k}\cdots J_{t+1}\boldsymbol{\delta}_t \in \ker(W_{\text{out}})$). When $H < |\mathcal{Q}_{\min}|$, $\mathcal{S}_{\mathrm{DFA}} = \mathbb{R}^H$ generically and no such invariant nullspace exists; SGD must therefore shrink $\|J_t \boldsymbol{\delta}_{t-1}\|$ at word boundaries, driving `prev-word 1-back` decoding to zero (**Figure 7E**) while leaving `same-word 1-back` intact (**Figure 7D**).

---

### Appendix B. Controlled DFA-vs-Trie Cross at Tight Capacity ($H = 32$)

![Controlled real-English cross at H=32 showing identical dimensionality invariance to Trie and stronger Trie compression](../figures/compare/fig_dfa_vs_trie_cross_h32.jpg)

**Figure B1.** Full replication of the controlled 5-vocabulary real-English cross at tighter capacity ($H = 32$, 5 vanilla SGD seeds). Effective dimensionality stays completely invariant across a $4\times$ jump in trie size (`PR = 6.6 → 5.5 → 5.3`) while doubling across minimal DFA size (`PR = 4.6 → 5.5 → 9.0`), and full-state trie readout drops to `0.54` (`dfa13_trie60`) and `0.75` (`dfa25_trie120`) while minimal DFA stays at `1.00`.

---

### Appendix C. Exploratory Synaptic Weight and Digraph-Motif Scaling

![Clustered weight matrices and signed weight distributions across DFA size](../figures/main/fig_weight_matrices_labeled.jpg)

**Figure C1.** Input ($W_{xh}$) and recurrent ($W_{hh}$) weight matrices and signed weight densities across minimal DFA size (50 mixed English vocabularies, $H = 100$, seed 1, vanilla SGD).

![Quantitative scaling of weight norms, graph structure, dyad motifs, and triad motifs vs minimal DFA size](../figures/main/fig_weight_motifs_3x4.jpg)

**Figure C2.** Exploratory scaling of Frobenius norms ($\|W_{xh}\|_F$: `1.5 → 17.1`, $R^2 = 0.95$; $\|W_{hh}\|_F$: `1.9 → 8.4`, $R^2 = 0.94$; $\|W_{\text{out}}\|_F$: `1.8 → 13.6`, $R^2 = 0.97$), input-drive fraction, top-1 letter mass, global edge density, shortest path length, and density-matched ($q = 0.75$) recurrent dyad/triad motifs across minimal DFA size.
