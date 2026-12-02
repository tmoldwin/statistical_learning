# A Recurrent Network Theory of Statistical Learning: Active Minimal Automata, Fading Prefix Echoes, and Dimensionality Scaling

> Working manuscript draft ([PDF](paper/draft.pdf) Â· [LaTeX](paper/draft.tex) Â· [Markdown](paper/draft.md) Â· [HTML](paper/draft.html)) Â· ELSC Annual Retreat 2026 Poster: [PDF](poster/poster.pdf) Â· [HTML](poster/index.html)

**Toviah Moldwin, Raneem Mahajne, and Idan Segev**  
Edmond and Lily Safra Center for Brain Sciences, The Hebrew University of Jerusalem

---

## Highlights

- Next-character RNNs actively maintain the **minimal DFA** at the high-variance surface of population activity.
- A controlled real-English cross shows that **neural dimensionality**, unit decorrelation, and capacity scale **purely with minimal DFA size**, remaining invariant to a 4× increase in prefix-tree (trie) size.
- **Learning speed** scales with **both** minimal DFA size (6×) and trie / word count (7.6×).
- Below the surface, irrelevant past-letter history peaks early during training and decays as cross-entropy falls and words are learned, with tighter hidden capacity ($`H = 16`$) discarding more history and separating trie from minimal DFA.
- On short words with ample capacity, those fading echoes span the whole word, making current letter, start position, and whole-word identity linearly readable up to the causal trie ceiling "for free."

---

## Abstract

When we listen to speech, words run together without pauses, yet infants and adults quickly learn where words begin and end—a process called statistical learning. Classic theories split into two camps: *transitional-probability models* mark boundaries wherever the next sound becomes hard to predict, whereas *chunking, cohort, and Bayesian lexicon models* track distinct partial and whole words. Here, we test what a simple recurrent neural network (RNN) trained solely on next-character prediction actually builds across five sets of **real English vocabularies**, contrasting the maximally compressed **minimal deterministic finite automaton (minimal DFA)** against the lossless **prefix tree (trie)**. We find a sharp functional dissociation between **active predictive state** and **passive fading memory**. At the high-variance **surface** of population activity (top principal components and output readout), networks organize cleanly around the **minimal DFA**—clustering distinct prefixes that share identical legal continuations (within-DFA cosine ≈ 0.68–0.85 vs. ≈ 0.00 between states) and anchoring recurring word loops to a shared boundary hub. Across 50 mixed-length English vocabularies ($`H = 100`$, DFA 4–49), learning time ($`R^2 = 0.92`$), unit decorrelation ($`\langle\lvert r\rvert\rangle`$: 0.38 → 0.19), dimensionality expansion, and near-orthogonal state packing all scale with automaton complexity. Crucially, because DFA size and trie size covary in random vocabularies ($`r = 0.95`$), we designed a **controlled five-vocabulary real-English cross** varying minimal DFA size 4× (`13 → 25 → 49`) at fixed trie size (`60`) and varying trie size 4× (`30 → 60 → 120`) at fixed minimal DFA size (`25`). This cross reveals a clean double dissociation: **network dimensionality** (participation ratio `6.3 → 13.3`, $`d_{90}`$ `8.4 → 20.2`), unit decorrelation, and capacity limits scale **purely with minimal DFA size**—remaining completely flat across a 4× jump in trie size (`PR = 8.4 → 7.6 → 8.4`, $`d_{90} = 12.0 \to 11.8 \to 12.2`$)—whereas **learning time** scales with **both** minimal DFA size (6.0×) and trie / word count (7.6×). Finally, tracking letter lookbacks (0–8 steps back) alongside minimal DFA, trie, inverted validation cross-entropy, and word accuracy over training at tight ($`H = 16`$) versus ample ($`H = 100`$) capacity shows what lives **below the surface**: irrelevant past letters peak early and decline as prediction improves, with tighter capacity discarding more history and separating trie from minimal DFA even while solving the task. Consequently, whole-word identity and word-position readouts on short words require no dedicated lexical slots—they follow straightforwardly up to the causal trie ceiling whenever words finish before the fading prefix echo decays.

**Keywords:** Statistical learning; Word segmentation; Predictive processing; Deterministic finite automata; Prefix trees; Recurrent neural networks; Representational dimensionality

---

## 1. Introduction

### 1.1 What do learners actually store during statistical learning?

Spoken language arrives as a continuous stream of sound with few reliable pauses between words. Yet 8-month-old infants, adults, and even non-human animals rapidly extract word-like patterns from just minutes of passive listening, with no feedback or instruction (Saffran, Aslin, & Newport, 1996; Aslin, Saffran, & Newport, 1998; Toro & Trobalón, 2005; Batterink, Paller, & Reber, 2019). Despite decades of behavioral and neural research, a basic question remains open: **What internal representation does a learner actually build when picking up words from an unsegmented stream?**

### 1.2 Two existing accounts: Local transitions and stored word chunks

Computational theories of statistical word segmentation have largely followed two paths (Thiessen, Kronstein, & Hufnagle, 2013):

1. **Local transitional-probability (TP) models** propose that learners track adjacent sound transitions—forward $`P(x_t \mid x_{t-1})`$ or backward $`P(x_{t-1} \mid x_t)`$—and place word boundaries wherever predictability drops (Saffran et al., 1996; Aslin et al., 1998; Pelucchi, Hay, & Saffran, 2009). This works for uniform non-overlapping artificial languages, but real vocabularies contain variable-length words, shared stems, and nested words (*hat* inside *hate*; *ate* inside *plate* and *slate*) where adjacent pairs are ambiguous.
2. **Explicit chunking, cohort, and Bayesian lexicon models**—such as PARSER (Perruchet & Vinter, 1998), TRACX (French, Addyman, & Mareschal, 2011), cohort models (Marslen-Wilson, 1987), and Bayesian word segmentation (Goldwater, Griffiths, & Johnson, 2009; Frank, Goldwater, Griffiths, & Tenenbaum, 2010)—handle overlapping variable-length words by explicitly extracting and storing discrete word entries in a mental dictionary.

### 1.3 Minimal DFA versus Prefix Tree (Trie) in recurrent predictive circuits

Here we examine a third, biologically grounded account: that statistical learning emerges when a recurrent neural circuit simply learns to predict the next symbol in a continuous stream, without built-in boundary detectors or explicit word slots (Buonomano & Maass, 2009; Sussillo & Barak, 2013; Barak, 2017; Vyas et al., 2020; Rao & Ballard, 1999; Friston, 2005; Clark, 2013). Classic work showed that simple recurrent networks (SRNs) trained on next-symbol prediction internalize finite-state machines (Cleeremans, Servan-Schreiber, & McClelland, 1989) and exhibit prediction-error spikes at word boundaries (Elman, 1990), while recent hippocampal recordings show that sequence learning drives neural populations to decorrelate into an **orthogonalized state machine** (Sun et al., 2025).

Formal language theory defines two sharply contrasted structures for tracking an unsegmented word stream (Marr, 1982; Crutchfield & Young, 1989; Littman, Sutton, & Singh, 2001):

- **The Prefix Tree (Trie)** sits at the lossless lexical extreme: every unique partial word $`w_{1:i}`$ (`p`, `pl`, `pla`, `plat`, `plate`) gets its own distinct state, ending in a distinct leaf for each completed word. Crucially, knowing the exact trie state deterministically specifies current letter, start-aligned position, and (at word completion) whole-word identity.
- **The Minimal Deterministic Finite Automaton (Minimal DFA)** sits at the maximally compressed predictive extreme: it collapses the trie by merging any two partial words that share the *exact same* legal future continuations (Myhill–Nerode equivalence classes)—for example merging `a`, `pla`, and `sla` (all predicting `t → e → word end`) and collapsing all completed words into a shared word-boundary accept hub.

**Figure 1A** compares the unfolded **prefix tree (trie; 23 unique prefixes)** directly alongside the color-matched **minimal DFA (9 states)** for our seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`), showing both prefix branching (`pl`/`sl` → `-ate` vs. `-um`) and cross-length suffix merging (`a`/`pla`/`sla` → `t` → `e`, `plu`/`slu` → `m`, `ca`/`ha` → `t`) into a shared word-boundary accept hub.

![Prefix tree and minimal DFA of the seven-word lexicon, Elman RNN and BPTT training setup, and unsupervised acquisition](paper/figures/demo/fig01_dfa_rnn_learning_c3_v3.jpg)

**Figure 1.** Theoretical framework, model architecture, and unsupervised word acquisition on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`). **A:** Unfolded **prefix tree (trie; 23 prefixes, left)** alongside its color-matched **minimal deterministic finite automaton (minimal DFA; 9 states, right)**, showing how distinct prefixes sharing identical legal continuations merge into shared predictive states and a single word-boundary accept hub. **B:** Single-layer Elman RNN architecture (top) and sliding-window truncated BPTT training setup (bottom), trained solely by next-character cross-entropy loss with no spaces or word labels. **C:** Training and validation cross-entropy per character (blue, green; left axis) alongside out-of-vocabulary error (dashed orange) and total-variation distance from the uniform training word distribution ($`\mathrm{TV}(P_{\text{gen}}, U)`$, dotted indigo; right axis) during free generation ($`H = 50`$, seed 1; top), with sample text generated before training (red = invalid) versus after training (green = valid vocabulary words across all three endings; bottom).

This formal contrast raises three specific questions that structure our investigation:

1. **Surface vs. below the surface:** In an unsegmented stream, does a predictive RNN collapse onto the minimal DFA, or does it preserve the full trie below the high-variance surface?
2. **Complexity scaling:** Does **learning difficulty** and **network dimensionality** (number of active dimensions, unit decorrelation, orthogonal packing) scale with **minimal DFA size** or **trie size**?
3. **Active maintenance vs. passive fading memory:** When trie distinctions *are* readable below the surface, is the network actively maintaining the trie—or are irrelevant prefix distinctions simply passive fading echoes that collapse toward the minimal DFA when hidden capacity shrinks or shared middles lengthen?

---

## 2. Computational Framework and Methods

### 2.1 Unsegmented streams, tries, and minimal DFAs

Each stream was generated by concatenating uniformly sampled words from a finite real-English vocabulary $`\mathcal{V}`$ with no spaces or boundary markers. For every vocabulary, we constructed both its unfolded **prefix tree (trie)** (one node per unique non-empty partial word $`w_{1:i}`$) and its exact **minimal DFA** $`\mathcal{M}_{\min}(\mathcal{V})`$ (state set $`\mathcal{Q}_{\min}`$) by looping every completed word back to the root and applying Hopcroft minimization. At each character step $`t`$, our primary ground-truth targets are the **minimal DFA state** ($`s_t \in \mathcal{Q}_{\min}`$) and the **trie / prefix state** ($`p_t = w_{1:i}`$). In our short-word corollary (Section 3.4, **Figure 8D**), we also evaluate the four derived lexical labels—current character ($`c_t`$), word identity ($`w_t`$), position from beginning ($`p_t^{\rightarrow}`$), and position from end ($`p_t^{\leftarrow}`$)—all of which follow causally from $`p_t`$.

### 2.2 Experimental vocabularies (all real English)

Because different questions require different lexical controls, we used three targeted real-English vocabulary sets:

1. **Diagnostic 7-word lexicon** (`seven_word_c3_demo_ns`; DFA 9, Trie 23): `ate, cat, hat, plate, plum, slate, slum` (lengths 3–5; 10 letters). Tests surface minimal-DFA geometry, closed-loop word trajectories, and deeper trie readout (**Figures 1–3**).
2. **50 mixed-length English vocabularies** (`mixed_vocab_dfa_ns`; DFA 4–49, Trie 4–125, $`r = 0.95`$): random draws of 1–25 words from an 80-word English bank (20 each of lengths 3–6). Maps observational scaling of learning speed, dimensionality, and unit decorrelation (**Figure 4**), with an 8-word vocabulary (`DFA 22`) also tracked across training snapshots at $`H = 16`$ and $`H = 100`$ (**Figure 6**).
3. **Controlled 5-vocabulary real-English cross** (`dfa_vs_trie_cross_snap_ns`): five 5-letter vocabularies spanning an exact 1× / 2× / 4× cross in (DFA, Trie) space—horizontal arm varying minimal DFA at fixed Trie = 60 ($`N = 12`$ words: `dfa13_trie60`, `dfa25_trie60`, `dfa49_trie60`), and vertical arm varying Trie at fixed minimal DFA = 25 (matched alphabet 19–20: `dfa25_trie30`, `dfa25_trie60`, `dfa25_trie120`). Causally separates minimal DFA size from trie size for learning speed, dimensionality, and capacity (**Figures 5, S1**).

### 2.3 Recurrent neural network architecture and training

All main experiments trained single-layer Elman RNNs (**Figure 1B**):

```math
\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h), \qquad \hat{\mathbf{p}}_{t+1} = \mathrm{softmax}(W_{\text{out}}\mathbf{h}_t + \mathbf{b}_y)
```

where $`\mathbf{x}_t \in \{0,1\}^{\lvert\Sigma\rvert}`$ is the one-hot current letter and $`\mathbf{h}_t \in (-1,1)^H`$ is the hidden state. Models were trained with NumPy/Adagrad and truncated BPTT to minimize next-character cross-entropy loss with mild $`L_2`$ weight decay ($`\lambda = 10^{-4}`$). Training configs per dataset:
- **Diagnostic 7-word lexicon:** $`H = 50`$, 6 seeds, dropout $`p = 0.10`$, window 20.
- **50 mixed-length vocabularies:** $`H = 100`$, seed 1, dropout $`p = 0.25`$, learning rate 0.04–0.10.
- **Controlled 5-vocabulary cross:** **identical** hyperparameters across all five vocabularies ($`H \in \{32, 100\}`$, 5 seeds each, 100,000-char stream, window 20, learning rate 0.05, dropout $`p = 0.25`$, `min_checkpoint_iter = 100`, weight snapshots saved every checkpoint) for an exact apples-to-apples speed and dimensionality comparison.
- **Long-shared-middle real English (`eng_ight_press`):** $`H \in \{8, 12, 16, 24, 32, 50, 100\}`$, 3 seeds each, weight snapshots saved throughout training.

Every 20–50 iterations, we evaluated free-generation **word error** (fraction of generated characters not parseable into valid words in $`\mathcal{V}^*`$; **word accuracy** $`= 1 - \text{word error}`$) and stopped early once word error stayed ≤ 3% for consecutive checks (or plateaued). On the 7-word demo we also tracked total-variation distance $`\mathrm{TV}(P_{\text{gen}}, U)`$ against the uniform word distribution to verify that low error does not come from mode collapse.

### 2.4 Measuring geometry, dimensionality, linear readouts, and within-word decay

- **Population geometry & dimensionality:** On held-out streams (or closed-loop rollouts), we computed PCA variance spectra, **effective dimensionality** via the participation ratio $`\mathrm{PR} = (\sum_i \lambda_i)^2 / \sum_i \lambda_i^2`$ and $`d_{90}`$ (PCs needed for 90% variance), **unit decorrelation** via mean absolute pairwise unit correlation $`\langle\lvert r\rvert\rangle`$, and pairwise cosine similarity within vs. between minimal-DFA states (across distinct prefixes). For snapshot runs, we evaluated $`\mathrm{PR}`$ and linear readouts at log-spaced checkpoints across training.
- **Linear decoding & oracles:** We trained 5-fold stratified cross-validated logistic regression classifiers on top-$`k`$ PCs, random unit subsets, or full $`\mathbf{h}_t`$, reporting chance-corrected accuracy $`\mathrm{Acc}_{\text{cc}} = (\mathrm{Acc} - 1/K)/(1 - 1/K)`$ (`0` = chance, `1` = perfect). To benchmark derived lexical features against what is causally achievable from each formal state, we compare against the **DFA-state oracle** (best accuracy given only $`s_t`$) and the **trie oracle** (best accuracy given exact prefix $`p_t`$, the causal ceiling).
- **Non-circular within-word decomposition (`eng_ight_press`):** To avoid the confound that fixed word spelling makes generic $`k`$-back letters predictable from the current letter alone, we aligned occurrences of each word family to its shared middle (`pre, i, g, h, t, suf` and `pre, p, r, e, s, s, i, suf`) and decoded three **statistically independent** variables at each letter position (all chance-corrected): (1) **DFA track** (which suffix family the word belongs to—needed to predict the ending), (2) **merged prefix within track** (which specific start prefix began the word *given* its DFA track—pure trie-only information, not needed for prediction), and (3) **previous word** (past-word history before the current word—not needed).

---

## 3. Results

### 3.1 Surface minimal-DFA geometry versus deeper prefix readouts on a short overlapping lexicon

**Vocabulary:** *Diagnostic 7-word real-English lexicon (`ate, cat, hat, plate, plum, slate, slum`; lengths 3–5; DFA = 9, Trie = 23; $`H = 50`$, 6 seeds).*

Training solely on next-character prediction rapidly solves the unsegmented stream (**Figure 1C**): validation cross-entropy drops to the branching floor (~0.55 nats/char), free-generation word error falls below 3% (2.6% on seed 1), and $`\mathrm{TV}(P_{\text{gen}}, U)`$ drops from ~95% to ~14%, confirming balanced generation across all seven words.

Aligning hidden-unit activity above next-character predictions (**Figure 2**) shows how the network implements prediction online relative to the vocabulary's prefix tree and minimal DFA (**Figure 1A**). Inside deterministic stems, probability locks near 1.0; at branching prefixes (`pl`, `sl`), probability splits 50/50 between `a` and `u`; and at every word completion—across 3-, 4-, and 5-letter words—probability spreads evenly across all valid word-starting letters (**Figure 2A**). Averaging hidden activity by partial word across all 23 unique prefixes reveals crisp blocks aligned directly to minimal-DFA states in biclustered activations and averaged predictions (**Figure 2B**), grouping `{p, s}`, `{c, h}`, `{pl, sl}`, `{ca, ha}`, `{pla, sla}`, `{plu, slu}`, `{at, plat, slat}`, and all seven completed words into a shared word-boundary accept hub.

![Full-width sequential and prefix-condensed hidden activations and next-character predictions on the seven-word lexicon](paper/figures/demo/fig02_dfa_act_prob_c3_v5.jpg)

**Figure 2.** Aligned hidden-unit activity and next-character predictions on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1). **A:** Sequential stream excerpt (`plum plate cat hat ate slum slate`): hierarchically clustered hidden activations ($`\tanh`$, top) aligned column-for-column above next-character probability distributions $`P(x_{t+1} \mid x_{1:t})`$ (bottom; red dots = actual next letter; tick color = minimal DFA state from **Figure 1A**). **B:** Prefix-condensed activity averaged across all 23 unique partial words (top) aligned above matching averaged predictions (bottom), showing crisp minimal-DFA blocks and a shared 7-word boundary probability band.

Inspecting the prefix-by-prefix correlation matrix (**Figure 3A**), the **surface** 2D PCA geometry (top 2 PCs, 45.5% of variance; **Figure 3B**), closed-loop word trajectories (**Figure 3C**), and **deeper** population dimensions (**Figure 3D–E**) reveals a clean representational split:
- **At the surface (correlation blocks, 2D PCA, and recurring word loops):** Partial words sharing the same minimal DFA state form crisp positive correlation blocks (**Figure 3A**) and tight, nearly orthogonal islands in 2D PCA (**Figure 3B**; `minimal DFA, distinct prefixes` cosine = 0.68 vs. `between-state` = 0.04; **Figure 3D**). During free generation in that exact same PCA plane (**Figure 3C**), each word unfolds as a reproducible directed loop leaving from and returning to the shared word-boundary accept hub (`same-word trajectory cosine = 0.95 ± 0.04` vs. `different-word = 0.53 ± 0.19` in full $`H = 50`$ space). Linear DFA readout saturates at `1.00` within just **3–4 PCs** (or ~8 random units; **Figure 3E**).
- **Below the surface (PCs 5–50):** Distinct prefixes sharing the same minimal DFA state do *not* collapse to a single point—repeats of the exact same prefix align even more tightly (`prefix (trie), exact repeats` cosine = 0.94; **Figure 3D**), and linear readout of the full unmerged **trie state** climbs steadily across lower-variance dimensions to **`0.90`** at full $`H = 50`$ (`+0.50` above its `0.40` DFA-only oracle; **Figure 3E**).

![Prefix correlation matrix, surface minimal-DFA geometry, closed-loop trajectories, cosine alignment, and condensed decoding on the 7-word diagnostic lexicon](paper/figures/demo/fig03_pca_and_decoding_c3_v6.jpg)

**Figure 3.** Prefix correlation geometry, surface minimal-DFA clustering, closed-loop word trajectories, and deeper trie readouts on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1). **A:** Pairwise Pearson correlation matrix of averaged hidden states across all 23 unique partial words (tick color = minimal DFA state), showing crisp blocks aligned with minimal DFA states across words, lengths, and endings. **B:** 2D PCA of all 23 averaged prefix states (PC1: 24.8%, PC2: 20.7%) annotated by prefix and colored by minimal DFA state. **C:** 160-step closed-loop rollout in the exact same PCA plane (arrows colored by word; dotted grey = word-end returns; dark teal = completed-word accept hub), with inset comparing full-space trajectory cosine similarity for same (`0.95 ± 0.04`) versus different (`0.53 ± 0.19`) words. **D:** Single-timestep pairwise cosine similarity comparing exact **prefix (trie)** repeats (`0.94` within vs. `0.11` between) against distinct prefixes sharing the same **minimal DFA state** (`0.68` within vs. `0.04` between). **E:** Chance-corrected linear decoding of minimal DFA state (blue) versus prefix / trie state (indigo) from top-$`k`$ PCs (solid) and random subsets of $`k`$ units (dashed ± s.d., 15 draws; `★` = full $`H = 50`$; dotted line = DFA-only oracle for trie, `0.40`). Minimal DFA saturates in 3–4 PCs, whereas trie state climbs across deeper dimensions to `0.90`.

This initial phenomenon poses two sharp questions: **(1)** As vocabularies grow, does learning difficulty and neural dimensionality scale with **minimal DFA size** or **trie size**? And **(2)** is the below-the-surface trie readout in **Figure 3E** an actively maintained representation, or simply a passive fading echo that survives because these words are only 3–5 letters long and $`H = 50`$ is generous?

---

### 3.2 Observational scaling across 50 mixed-length English vocabularies

**Vocabulary:** *50 random mixed-length English vocabularies (1–25 words of lengths 3–6 from an 80-word bank; DFA 4–49, Trie 4–125; $`H = 100`$, seed 1).*

Across all 50 vocabularies, learning time, population dimensionality, unit decorrelation, and orthogonal state packing scale smoothly with automaton complexity (**Figure 4**):
- **Learning speed (Figure 4A–C):** Training steps to reach ≤ 3% word error scale strongly with minimal DFA size ($`\log_{10}\text{iterations}`$ vs. DFA states: $`R^2 = 0.92`$, rising from ~300 steps to ~25,000 steps).
- **Dimensionality expansion via unit decorrelation (Figure 4D–E, G):** Larger vocabularies flatten the closed-loop PCA variance spectrum (from 3–5 active PCs to 15–20+ PCs) as individual hidden units break out of synchronous bands into independent time courses, driving mean absolute unit correlation $`\langle\lvert r\rvert\rangle`$ smoothly down from `0.38` to `0.19` across all 50 vocabularies (**Figure 4E, G**).
- **Near-orthogonal state packing (Figure 4F):** Distinct prefixes sharing the same **minimal DFA state** stay tightly aligned (`within-DFA` cosine ≈ 0.70–0.85), while cosine *between* distinct DFA states rises from negative values (≈ −0.38) toward zero (≈ +0.05)—packing states into roughly perpendicular directions, mirroring orthogonalized state machines in hippocampus (Sun et al., 2025).

![Scaling of acquisition curves, dimensionality, activation rasters, minimal-DFA cosine geometry, and unit decorrelation across 50 mixed vocabularies](paper/figures/compare/fig_mixed_scaling_and_geom_v9.jpg)

**Figure 4.** Observational scaling across 50 mixed-length English vocabularies ($`H = 100`$, seed 1). **A:** $`\log_{10}`$ training steps to ≤ 3% word error vs. minimal DFA size ($`R^2 = 0.92`$). **B–C:** Validation cross-entropy and word-error learning curves colored by DFA size. **D:** Closed-loop PC variance spectra. **E:** Representative 100-step hidden-unit activity rasters from DFA 4 to DFA 49 showing progressive unit decorrelation. **F:** Minimal-DFA population cosine geometry: within-DFA cosine across distinct prefixes (left), between-DFA cosine shifting toward near-orthogonality (center), and $`\Delta\cos`$ (right). **G:** Mean absolute unit correlation $`\langle\lvert r\rvert\rangle`$ across all 50 vocabularies vs. DFA size.

**The scaling confound:** Because these 50 vocabularies were sampled randomly, **minimal DFA size and trie size are tightly correlated ($`r = 0.95`$)**. Partial correlation on acquisition time suggests both trie size ($`\text{partial } r = +0.67, p = 1.1 \times 10^{-7}`$) and minimal DFA size ($`\text{partial } r = +0.38, p = 0.007`$) contribute—which calls for a direct controlled test separating the two.

---

### 3.3 Controlled real-English cross: Dimensionality tracks Minimal DFA purely, while learning speed tracks both

**Vocabulary:** *Controlled 5-vocabulary real-English cross (`dfa_vs_trie_cross_snap_ns`; all 5-letter everyday words, identical hyperparameters, 5 seeds each at $`H = 100`$ and $`H = 32`$, with training snapshots):*
- *Horizontal arm — **Vary Minimal DFA 1× → 2× → 4× at fixed Trie = 60** (exact same $`N = 12`$ words, length 5, entropy 0.717 bits/char):* `dfa13_trie60` (DFA 13: 3 rhyming families × 4), `dfa25_trie60` (DFA 25: 6 pairs; shared center), `dfa49_trie60` (DFA 49: 12 unmerged words).
- *Vertical arm — **Vary Trie 1× → 2× → 4× at fixed Minimal DFA = 25** (matched alphabet 19–20):* `dfa25_trie30` (Trie 30: 6 unmerged words), `dfa25_trie60` (Trie 60: 12 words; shared center), `dfa25_trie120` (Trie 120: 27 rhyming words across 5 families).

Disentangling DFA size from trie size produces a striking **double dissociation** (**Figure 5**; full $`H = 32`$ curves in **Supplementary Figure S1**):

1. **Network dimensionality, unit decorrelation, and capacity scale *purely* with minimal DFA size—zero dependence on trie size.**
   - Holding **minimal DFA fixed at 25** while quadrupling **trie size from 30 to 120** (from 6 words to 27 words) leaves the final cumulative PCA variance spectrum **virtually identical** (**Figure 5C**, bottom; all three curves superimpose). At $`H = 100`$, effective dimension stays flat ($`\mathrm{PR} = 8.4 \to 7.6 \to 8.4`$; $`d_{90} = 12.0 \to 11.8 \to 12.2`$) and unit correlation barely moves ($`\langle\lvert r\rvert\rangle = 0.26 \to 0.27 \to 0.24`$). The exact same invariance holds at $`H = 32`$ ($`\mathrm{PR} = 8.5 \to 8.7 \to 8.2`$; $`d_{90} = 10.0 \to 10.8 \to 10.0`$; **Supplementary Figure S1**).
   - Holding **trie fixed at 60** (exact same word count, length, and per-character entropy) while quadrupling **minimal DFA from 13 to 49** causes the PCA variance curves to fan out widely (**Figure 5C**, top): effective dimension **more than doubles** ($`\mathrm{PR} = 6.3 \to 7.6 \to 13.3`$ at $`H=100`$; `7.5 → 8.7 → 13.7` at $`H=32`$), $`d_{90}`$ rises from `8.4 → 20.2`, and unit correlation drops sharply ($`\langle\lvert r\rvert\rangle = 0.30 \to 0.19`$ at $`H=100`$; `0.24 → 0.16` at $`H=32`$).
   - Tracking $`\mathrm{PR}`$ over training snapshots (**Figure 5B**) reveals a two-phase trajectory: every network first compresses from random initialization down to ~2–4 dimensions, then expands to the exact dimensionality required by its **minimal DFA**.
   - Capacity limits follow the same rule: at $`H = 32`$, `dfa25_trie120` (27 words, Trie 120) still solves 5/5 seeds (`96.5%` mean accuracy), whereas `dfa49_trie60` (only 12 words, half the trie, double the DFA) hits capacity limits (only 1/5 seeds reaches ≤ 3% error).

2. **Learning speed scales with *both* minimal DFA size and trie / word count.**
   - At $`H = 100`$ (5/5 solved on every vocabulary), quadrupling minimal DFA at fixed trie slows acquisition **6.0×** (`930 → 1,830 → 5,550` steps; **Figure 5A**, top), and quadrupling trie / word count at fixed minimal DFA slows acquisition **7.6×** (`1,120 → 1,830 → 8,470` steps; **Figure 5A**, bottom; same pattern at $`H = 32`$, **Supplementary Figure S1**).
   - Mechanistically, larger minimal DFAs slow learning because the network must carve out and orthogonalize more predictive states, whereas larger tries at fixed DFA slow learning because more distinct start letters (and 4.5× less frequent individual words) must be routed into those same 25 DFA states—requiring longer training without recruiting any additional neural dimensions.

3. **Surface vs. below-the-surface readouts (Figure 5D):** Minimal DFA hits `1.00` within **5–8 PCs** for all five vocabularies at both $`H = 100`$ and $`H = 32`$. By contrast, trie readout stays well below 1.0 in the top PCs, reaching `0.85–0.92` at full $`H = 100`$ and dropping to **`0.65`** at full $`H = 32`$ on the heavy-merging vocabularies (`dfa13_trie60` and `dfa25_trie120`; **Supplementary Figure S1**).

![Controlled real-English cross at H=100 showing learning curves, dimensionality over training, PCA spectrum, and surface vs deeper PCs](paper/figures/compare/fig_dfa_vs_trie_cross_h100.jpg)

**Figure 5.** Controlled 5-vocabulary real-English cross separating minimal DFA size from trie size ($`H = 100`$, mean ± s.e.m. across 5 seeds; identical training hyperparameters). **Top row:** Varying minimal DFA `13 → 25 → 49` at fixed Trie = 60 ($`N = 12`$ five-letter words, fixed entropy/char). **Bottom row:** Varying trie `30 → 60 → 120` at fixed minimal DFA = 25 (matched alphabet 19–20). **A:** Free-generation word-accuracy learning curves (dashed line = 97% criterion). **B:** Effective dimensionality ($`\mathrm{PR}`$) across training snapshots. **C:** Final cumulative PCA variance spectra (dashed line = 90%; legend gives mean $`\mathrm{PR}`$ and unit correlation $`\langle\lvert r\rvert\rangle`$). Curves fan out sharply with DFA size (top) but superimpose identically across a 4× jump in trie size (bottom). **D:** Surface vs. deeper linear decoding of minimal DFA (solid) and trie state (dashed) across top-$`k`$ PCs.

---

### 3.4 Capacity-driven forgetting of cross-boundary letter history scales with DFA size

**Vocabulary:** *Controlled real-English DFA sweep (`DFA 13`, `DFA 25`, `DFA 49`, all 12 five-letter words at fixed `Trie = 60` from Figure 5), trained with vanilla SGD ($`\eta = 0.01`$, no dropout, fixed 16,000 steps) across nine hidden sizes ($`H \in \{8, 12, 16, 24, 32, 48, 64, 96, 128\}`$, 6 independent-corpus seeds each; 162 runs total).*

If dimensionality tracks only the minimal DFA (**Figure 5**), why can linear probes still read out past letters and full prefixes on short words? Tracking linear decoding of minimal DFA state, trie state, and three past-letter horizons (`1`, `2`, and `4` letters back) alongside inverted validation cross-entropy and free-generation word accuracy under vanilla SGD reveals a clean capacity-dependent forgetting mechanism (**Figure 6**):

- **Tight capacity peaks above, then collapses down to, the minimal-DFA oracle (Figure 6A vs. 6B):** To separate genuine memory of past letters from what is already implied by the minimal DFA state, we computed the exact linear-probe **DFA oracle** (dashed horizontal lines) on one-hot minimal DFA states. On the hardest vocabulary (`DFA 49`), a tight network ($`H = 12`$, **Figure 6A**) first overshoots every DFA oracle around iteration ~1,000 (`1 back`: `0.90` vs. oracle `0.64`; `2 back`: `0.70` vs. `0.46`; `4 back`: `0.30` vs. `0.10`), and then **decays straight back down onto those exact DFA oracle floors** (`0.71`, `0.50`, `0.12`) as minimal DFA locks at `1.00` and word accuracy reaches `97%`. By contrast, an ample network ($`H = 128`$, **Figure 6B**) rises smoothly and stays **permanently high above every DFA oracle** (`0.98`, `0.95`, `0.66`)—preserving fading echoes of past letters in its spare dimensions.
- **Post-peak decay vanishes once hidden capacity exceeds minimal DFA size (Figure 6C):** Across the full capacity sweep on `DFA 49`, post-peak decay (`peak − final`) for all three lookbacks (`1`, `2`, and `4` letters back) stays large (`0.13–0.21`) whenever $`H < 49`$ and **drops to near zero (`~0.01–0.02`) right above $`H = 49`$**.
- **Tight capacity collapses to the DFA oracle on both same-word and previous-word letters (Figure 6D):** Splitting 2-back letters into **same-word** versus **previous-word** reveals a subtle but exact match to minimal-DFA theory. Even for `same-word` 2-back on `DFA 49`, the DFA oracle is `0.72` (not `1.00`) because all 12 words merge into a single shared accept hub at word completion; conversely, for `previous-word` 2-back, the DFA oracle is slightly above zero (`0.08`, `0.15`, `0.17` for `DFA 49`, `25`, `13`) purely because knowing current within-word position predicts the letter distribution at the corresponding position of the prior word. At tight capacity ($`H = 8\text{–}12`$), **all four RNN curves collapse right onto their exact DFA oracle floors** (`0.09` vs. `0.08`, `0.16` vs. `0.15`, `0.26` vs. `0.17` for previous-word; `0.77` vs. `0.72` for same-word). As $`H`$ grows, previous-word decoding lifts off the DFA oracle in exact order of DFA complexity (`DFA 13 → DFA 25 → DFA 49`; e.g. at $`H = 32`$: `0.72 → 0.64 → 0.50`), showing that larger minimal DFAs require more units before the network can afford to carry echoes across word boundaries.

**Short-word corollary:** Because knowing the exact prefix (trie state) deterministically specifies current character, start-aligned position, and (at word completion) whole-word identity, any vocabulary short enough to finish before that fading echo decays yields high linear readouts of derived lexical features when $`H \gg |\mathcal{Q}_{\min}|`$—without needing dedicated word slots.

![Clean 2x2 figure showing DFA 49 tight vs ample learning curves with DFA oracle lines, DFA 49 decay cutoff at H=49, and previous-word vs same-word collapse onto exact DFA oracles across DFA 13, 25, 49](paper/figures/compare/fig_multi_dfa_decay_2x2.jpg)

**Figure 6.** Capacity-driven forgetting collapses past-letter memory onto the minimal-DFA oracle (vanilla SGD, 6 independent-corpus seeds per condition, mean ± s.e.m.). **A–B:** Decoding of minimal DFA (red), trie state (pink), `1`, `2`, and `4` letters back (green to blue), matching-color **DFA oracle** baselines (horizontal dashed lines), free-generation word accuracy (dashed black), and inverted validation cross-entropy (dotted orange, right axis) over training on `DFA 49` at tight ($`H = 12`$, **A**) versus ample ($`H = 128`$, **B**) capacity. At tight capacity, past-letter decoding overshoots and then decays straight down to the DFA oracle floors (`0.64`, `0.46`, `0.10`); at ample capacity, it stays permanently above them. **C:** Post-peak decay (`peak − final`) for the same three lookbacks (`1`, `2`, `4` letters back) across $`H = 8\text{–}128`$ on `DFA 49`; forgetting drops to near zero once $`H`$ exceeds the 49 minimal DFA states. **D:** Final 2-back decoding split into previous-word letters across all three fixed-trie languages (`DFA 13`, `DFA 25`, `DFA 49`; light to dark blue) versus same-word letters on `DFA 49` (green), with matching-color horizontal dashed lines showing each curve's exact DFA oracle (`0.72` same-word; `0.17`, `0.15`, `0.08` previous-word). At tight capacity, every curve lands on its DFA oracle floor; as capacity grows, cross-boundary retention lifts off in order of minimal DFA size.

---

### 3.5 Direct word readout always trails trie-induced readout—confirming no dedicated word clusters

A direct test of whether the RNN forms coherent "word" representations (clustering a word's states around a shared lexical direction) is to compare a **direct linear word decoder** ($`h_t \to w`$) against a **trie-induced word decoder** that first decodes the network's trie/prefix state and maps it deterministically to word identity ($`\sum_p P(w\mid p)\,P_{\text{net}}(p\mid h_t)`$). If consecutive letters of a word shared a lexical subspace, direct word decoding would match or outperform classifying 60 individual trie states and summing. Across all three controlled fixed-trie vocabularies (`DFA 13`, `DFA 25`, `DFA 49`) and all nine hidden sizes ($`H = 8\text{–}128`$), the exact opposite occurs (**Figure 7**): **direct word readout strictly lags trie-induced word readout at every single capacity** (`0.34` vs. `0.64` at $`H = 8`$, even dropping below the DFA-induced baseline of `0.48`, and `0.81` vs. `0.85` at $`H = 128`$). Because consecutive characters of a word occupy scattered, near-orthogonal state vectors rather than a shared word cluster, a single linear hyperplane per word struggles to group them at tight $`H`$ and only approaches the trie-induced readout once large $`H`$ supplies enough spare dimensions to stitch the scattered prefix states together.

![Single-panel figure comparing direct word readout, word readout via trie readout, and word readout via DFA readout across hidden size H](paper/figures/compare/fig_word_direct_vs_trie.jpg)

**Figure 7.** Direct linear word-identity decoding ($`h_t \to w`$, solid blue) compared against word decoding induced by the network's trie readout ($`\sum_p P(w\mid p)\,P_{\text{net}}(p\mid h_t)`$, dashed pink) and minimal-DFA readout ($`\sum_q P(w\mid q)\,P_{\text{net}}(q\mid h_t)`$, dotted red), averaged across the three fixed-trie vocabularies (`DFA 13`, `DFA 25`, `DFA 49`; 12 five-letter words, 6 vanilla SGD seeds, mean ± s.e.m.). Direct word readout trails trie-induced readout at every hidden size—and falls even below DFA-induced readout at $`H = 8`$—showing that word identity is not stored as a coherent lexical cluster but read out piecemeal from scattered prefix states.

---

## 4. General Discussion

### 4.1 Active minimal DFA plus passive fading echoes: A unified recurrent theory of statistical learning

Classic theories of statistical learning oppose **forward predictability** (Saffran et al., 1996; Aslin et al., 1998) against **stored lexical chunks and cohorts** (Perruchet & Vinter, 1998; Goldwater et al., 2009; Frank et al., 2010; French et al., 2011; Marslen-Wilson, 1987). Our results resolve this tension not by claiming that RNNs store a permanently lossless prefix tree, but through a cleaner mechanistic distinction between **active predictive state** and **passive fading memory**:

1. **What the network actively builds and allocates dimensions to is the minimal DFA.** At the high-variance surface, hidden activity organizes around minimal-DFA equivalence classes and a shared word-boundary hub (**Figures 2–3**). Crucially, our controlled real-English cross (**Figure 5**) proves that **neural dimensionality ($`\mathrm{PR}`$, $`d_{90}`$), unit decorrelation, orthogonal state packing, and hidden-unit capacity scale *purely* with minimal DFA size**—remaining completely invariant across a 4× jump in trie size (`30 → 120`, 6 to 27 words) when minimal DFA size is held constant at 25.
2. **What lives below the surface is a capacity-limited fading echo of recent prefixes.** Under tight capacity ($`H < |\mathcal{Q}_{\min}|`$), past-letter decoding peaks during acquisition and then decays sharply as cross-boundary (previous-word) letters are selectively erased while within-word history and minimal DFA remain intact; once hidden capacity exceeds minimal DFA size, that decay vanishes and the erasure threshold shifts rightward with DFA size (**Figure 6**).
3. **Why short words look "lexical" while long shared stems look "minimal."** In short 3–6 letter words at generous capacity ($`H = 100`$), a 2–3 step passive echo spans the entire word—making the trie, start position, and whole-word identity linearly readable right up to the causal trie ceiling (**Figure 3**). When capacity is tight or shared stems are long, that echo dies out and the representation collapses toward the pure minimal DFA.

### 4.2 Biological recurrence, orthogonalized state machines, and classic sequence theory

Recent in vivo calcium imaging in mouse hippocampus showed that sequence learning drives neural populations to decorrelate into an **orthogonalized state machine** whose states point in nearly perpendicular directions (Sun et al., 2025). Our next-character RNNs exhibit a strikingly similar geometric reorganization—unit decorrelation ($`\langle\lvert r\rvert\rangle`$: 0.38 → 0.19), dimensionality expansion, and near-zero between-state cosine—and our controlled cross (**Figure 5**) demonstrates specifically that **minimal predictive state count (DFA), not raw trajectory or lexical count (trie), drives this expansion**. Unlike sparse hippocampal "state cells," dense $`\tanh`$ RNNs achieve near-orthogonal population states via distributed mixed selectivity, highlighting an open question about how Hebbian versus error-driven learning rules shape sparse versus distributed state machines across hippocampus and neocortex.

More broadly, our work connects classic SRN studies of finite-state learning and boundary error spikes (Cleeremans et al., 1989; Elman, 1990) and predictive-state theory (Crutchfield & Young, 1989; Littman et al., 2001; Liu et al., 2023; Shai et al., 2024) directly to unsupervised word segmentation and neural population geometry.

### 4.3 Four testable predictions for human behavior and brain recordings

1. **Learning difficulty should depend on both minimal DFA size and lexical branching, whereas neural dimensionality should track minimal DFA size alone:** When word count, length, and trie size are matched (as in `dfa13_trie60` vs. `dfa49_trie60`, **Figure 5**), larger minimal DFAs should yield slower learning *and* measurably higher neural population dimensionality / unit decorrelation in auditory cortex and hippocampus (extending Sun et al., 2025). Conversely, adding rhyming words that share existing endings (increasing trie size at fixed DFA) should slow acquisition without expanding neural dimensionality.
2. **Surface minimal-DFA clustering versus deeper fading prefix echoes in neural recordings:** In MEG, ECoG, or large-scale neural recordings during exposure to overlapping artificial languages (Schapiro et al., 2013, 2017; Batterink & Paller, 2017; Henin et al., 2021; Heilbron et al., 2022; Gwilliams et al., 2022), low-dimensional surface activity should cluster by **minimal DFA state**, while full-population decoders on **short words** should still recover unmerged prefixes up to the trie ceiling (**Figure 3**).
3. **Pruning of irrelevant history over training:** Neural decoding of task-irrelevant past sounds should peak early in exposure and decline as statistical predictability improves, with stronger compression toward minimal predictive states under tighter memory load (**Figure 6**).
4. **Two-sided oracle benchmarking:** Comparing neural decoding jointly against the **DFA-state oracle** (minimal predictive floor) and the **trie oracle** (causal prefix ceiling) cleanly separates features inherited for free from minimal prediction from features relying on fading prefix memory.

### 4.4 Limitations and next steps

Several simplifications bound our conclusions. First, our streams use discrete one-hot letters and uniform word frequencies without acoustic noise, coarticulation, or Zipfian skew; extending this framework to noisy continuous inputs naturally generalizes minimal DFAs to continuous belief-state ($`\varepsilon`$-machine) manifolds. Second, benchmarking these RNNs head-to-head against PARSER, TRACX, and Bayesian segmentation models on classic infant and adult behavioral paradigms (Saffran et al., 1996; Aslin et al., 1998; Frank et al., 2010) remains an important next step. Third, single-layer vanilla RNNs trained with backpropagation omit biological constraints such as Dale's law and local plasticity rules; testing E/I-constrained circuits, gated RNNs, and Transformers will clarify how architectural memory mechanisms shift the decay horizon of irrelevant prefix echoes. Exploratory weight and circuit-motif scaling analyses appear in **Supplementary Section S2**.

---

## References

Aslin, R. N., Saffran, J. R., & Newport, E. L. (1998). Computation of conditional probability statistics by 8-month-old infants. *Psychological Science*, 9(4), 321–324.

Barak, O. (2017). Recurrent neural networks as versatile tools of neuroscience research. *Current Opinion in Neurobiology*, 46, 1–6.

Batterink, L. J., & Paller, K. A. (2017). Online neural monitoring of statistical learning. *Cortex*, 90, 31–45.

Batterink, L. J., Paller, K. A., & Reber, P. J. (2019). Understanding the neural bases of implicit and statistical learning. *Topics in Cognitive Science*, 11(3), 482–503.

Brunel, N. (2016). Is cortical connectivity optimized for storing information? *Nature Neuroscience*, 19(5), 749–755.

Buonomano, D. V., & Maass, W. (2009). State-dependent computations: Spatiotemporal processing in cortical networks. *Nature Reviews Neuroscience*, 10(2), 113–125.

Clark, A. (2013). Whatever next? Predictive brains, situated agents, and the future of cognitive science. *Behavioral and Brain Sciences*, 36(3), 181–204.

Cleeremans, A., Servan-Schreiber, D., & McClelland, J. L. (1989). Finite state automata and simple recurrent networks. *Neural Computation*, 1(3), 372–381.

Crutchfield, J. P., & Young, K. (1989). Inferring statistical complexity. *Physical Review Letters*, 63(2), 105–108.

Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.

Frank, M. C., Goldwater, S., Griffiths, T. L., & Tenenbaum, J. B. (2010). Modeling human performance in statistical word segmentation. *Cognition*, 117(2), 107–125.

French, R. M., Addyman, C., & Mareschal, D. (2011). TRACX: A recognition-based connectionist framework for sequence segmentation and chunk extraction. *Psychological Review*, 118(4), 614–636.

Friston, K. (2005). A theory of cortical responses. *Philosophical Transactions of the Royal Society B*, 360(1456), 815–836.

Goldwater, S., Griffiths, T. L., & Johnson, M. (2009). A Bayesian framework for word segmentation: Exploring the effects of context. *Cognition*, 112(1), 21–54.

Gwilliams, L., King, J.-R., Marantz, A., & Poeppel, D. (2022). Neural dynamics of phoneme sequences reveal position-invariant code for content and order. *Nature Communications*, 13, 6606.

Heilbron, M., Armeni, K., Schoffelen, J.-M., Hagoort, P., & de Lange, F. P. (2022). A hierarchy of linguistic predictions during natural language comprehension. *Proceedings of the National Academy of Sciences*, 119(32), e2201968119.

Henin, S., Turk-Browne, N. B., Friedman, D., Liu, A., Dugan, P., Flinker, A., Doyle, W., Devinsky, O., & Melloni, L. (2021). Learning hierarchical sequence representations across human cortex and hippocampus. *Science Advances*, 7(8), eabc4530.

Littman, M. L., Sutton, R. S., & Singh, S. (2001). Predictive representations of state. *Advances in Neural Information Processing Systems*, 14.

Liu, B., Ash, J. T., Goel, S., Krishnamurthy, A., & Zhang, C. (2023). Transformers learn shortcuts to automata. *International Conference on Learning Representations (ICLR)*.

Mante, V., Sussillo, D., Shenoy, K. V., & Newsome, W. T. (2013). Context-dependent computation by recurrent dynamics in prefrontal cortex. *Nature*, 503(7474), 78–84.

Marr, D. (1982). *Vision: A computational investigation into the human representation and processing of visual information*. W. H. Freeman.

Marslen-Wilson, W. D. (1987). Functional parallelism in spoken word-recognition. *Cognition*, 25(1–2), 71–102.

Pelucchi, B., Hay, J. F., & Saffran, J. R. (2009). Statistical learning in a natural language by 8-month-old infants. *Child Development*, 80(3), 674–685.

Perin, R., Berger, T. K., & Markram, H. (2011). A synaptic organizing principle for cortical neuronal groups. *Proceedings of the National Academy of Sciences*, 108(13), 5419–5424.

Perruchet, P., & Vinter, A. (1998). PARSER: A model for word segmentation. *Journal of Memory and Language*, 39(2), 246–263.

Rao, R. P., & Ballard, D. H. (1999). Predictive coding in the visual cortex: A functional interpretation of some extra-classical receptive-field effects. *Nature Neuroscience*, 2(1), 79–87.

Reimann, M. W., Nolte, M., Scolamiero, M., Turner, K., Perin, R., Chindemi, G., Dłotko, P., Levi, R., Hess, K., & Markram, H. (2017). Cliques of neurons bound into cavities provide a missing link between structure and function. *Frontiers in Computational Neuroscience*, 11, 48.

Saffran, J. R., Aslin, R. N., & Newport, E. L. (1996). Statistical learning by 8-month-old infants. *Science*, 274(5294), 1926–1928.

Schapiro, A. C., Rogers, T. T., Cordova, N. I., Turk-Browne, N. B., & Botvinick, M. M. (2013). Neural representations of events arise from temporal community structure. *Nature Neuroscience*, 16(4), 486–492.

Schapiro, A. C., Turk-Browne, N. B., Botvinick, M. M., & Norman, K. A. (2017). Complementary learning systems within the hippocampus: A neural network modelling approach to reconciling episodic memory with statistical learning. *Philosophical Transactions of the Royal Society B*, 372(1711), 20160049.

Shai, A. S., Marzen, S. E., Teixeira, L., Oldenziel, A. G., & Riechers, P. M. (2024). Transformers represent belief state geometry in their residual stream. *Advances in Neural Information Processing Systems*, 37.

Song, S., Sjöström, P. J., Reigl, M., Nelson, S., & Chklovskii, D. B. (2005). Highly nonrandom features of synaptic connectivity in local cortical circuits. *PLOS Biology*, 3(3), e68.

Sun, W., Winnubst, J., Natrajan, M., Lai, C., Kajikawa, K., Bast, A., Michaelos, M., Gattoni, R., Stringer, C., Flickinger, D., Fitzgerald, J. E., & Spruston, N. (2025). Learning produces an orthogonalized state machine in the hippocampus. *Nature*, 640(8057), 165–175.

Sussillo, D., & Barak, O. (2013). Opening the black box: Low-dimensional dynamics in high-dimensional recurrent neural networks. *Neural Computation*, 25(3), 626–649.

Thiessen, E. D., Kronstein, A. T., & Hufnagle, D. G. (2013). The extraction and integration framework: A two-process account of statistical learning. *Psychological Bulletin*, 139(4), 792–814.

Toro, J. M., & Trobalón, J. B. (2005). Statistical computations over a speech stream in a rodent. *Perception & Psychophysics*, 67(5), 867–875.

Vyas, S., Golub, M. D., Sussillo, D., & Shenoy, K. V. (2020). Computation through neural population dynamics. *Annual Review of Neuroscience*, 43, 249–275.

---

## Supplementary Material

### S1. Controlled DFA-vs-Trie cross at tight capacity ($`H = 32`$)

![Controlled real-English cross at H=32 showing identical dimensionality invariance to Trie and stronger Trie compression](paper/figures/compare/fig_dfa_vs_trie_cross_h32.jpg)

**Supplementary Figure S1.** Full learning curves, dimensionality trajectories, PCA variance spectra, and surface-vs-deeper PC readouts for the controlled 5-vocabulary real-English cross at tighter capacity ($`H = 32`$, 5 seeds). Dimensionality remains completely invariant across a 4× jump in trie size (`PR = 8.5 → 8.7 → 8.2`, bottom panel C) while doubling across minimal DFA size (`PR = 7.5 → 8.7 → 13.7`, top panel C), and full-state trie readout drops to `0.65` on the heavy-merging vocabularies while minimal DFA stays at `1.00`.

---

### S2. Exploratory synaptic weight and recurrent digraph-motif analyses

#### Methods

To explore how learned connectivity co-varies with lexical complexity across the 50 mixed vocabularies ($`H = 100`$, seed 1, dropout $`p = 0.25`$), we measured Frobenius norms ($`\lVert W_{xh}\rVert_F`$, $`\lVert W_{hh}\rVert_F`$, $`\lVert W_{\text{out}}\rVert_F`$), the input-to-recurrent ratio ($`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$), per-unit mean input-drive fraction,

```math
\text{input-drive fraction}_i = \frac{\overline{\lvert W_{xh}\rvert}_i}{\overline{\lvert W_{xh}\rvert}_i + \overline{\lvert W_{hh}\rvert}_i}
```

averaged across hidden units $`i`$, and $`W_{xh}`$ **top-1 letter mass** (the mean across units of $`\max_j \lvert W_{xh,ij}\rvert / \sum_{j'} \lvert W_{xh,ij'}\rvert`$). Recurrent digraph metrics were computed on off-diagonal $`\lvert W_{hh}\rvert`$ under two thresholds: (i) a **mean threshold** ($`\lvert W_{hh,ij}\rvert \ge \mathrm{mean}(\lvert W_{hh}\rvert)`$) for edge density and undirected mean shortest path length, and (ii) a **density-matched quantile threshold** (top 25% strongest edges, $`q = 0.75`$) for asymmetric versus mutual dyads and feedforward ($`i \to j \to k, i \to k`$) versus cyclic ($`i \to j \to k \to i`$) 3-node motifs. Complexity trends were fitted by choosing the best-fitting monotonic curve (linear, sigmoid, exponential-asymptote, or hyperbola) by adjusted $`R^2`$.

#### Observations

Relative to random initialization, trained weight matrices display **letter-columnar structure** in $`W_{xh}`$ and **locally clumped blocks** in $`W_{hh}`$ (**Supplementary Figure S2A**). Across all 50 lexicons, signed weight densities shift in opposite directions across the two pathways (**Supplementary Figure S2B**): larger minimal DFAs are associated with broader $`W_{xh}`$ distributions and narrower $`W_{hh}`$ distributions concentrated around zero.

![Clustered weight matrices and signed weight distributions across DFA size](paper/figures/main/fig_weight_matrices_labeled.jpg)

**Supplementary Figure S2.** Input ($`W_{xh}`$) and recurrent ($`W_{hh}`$) weight matrices and signed weight densities across minimal DFA size ($`H = 100`$, seed 1). **A:** Hierarchically clustered $`W_{xh}`$ (top) and $`W_{hh}`$ (bottom) at random initialization versus trained lexicons of DFA sizes 8 (3 words), 9 (2 words), and 13 (5 words). **B:** Signed weight density curves across all 50 mixed vocabularies colored by DFA size.

Across 12 quantitative synaptic and directed-graph metrics plotted against minimal DFA size (**Supplementary Figure S3**):

- **Synaptic norms and input–recurrent ratio (Supplementary Figure S3A)**: Input norm $`\lVert W_{xh}\rVert_F`$ ($`R^2 = 0.91`$, ≈ 10 → 27) and readout norm $`\lVert W_{\text{out}}\rVert_F`$ ($`R^2 = 0.91`$, ≈ 3 → 9) rise with DFA size, whereas recurrent norm $`\lVert W_{hh}\rVert_F`$ drops from small automata (≈ 18–23) to a plateau near ≈ 8 above DFA ≈ 15 ($`R^2 = 0.77`$), producing a steep rise in $`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$ (≈ 0.4 → 3.3, $`R^2 = 0.95`$).
- **Input drive, input-tuning breadth, and global graph sparsity (Supplementary Figure S3B)**: Mean per-unit input-drive fraction rises from ≈ 0.55 to ≈ 0.89 ($`R^2 = 0.94`$), while $`W_{xh}`$ top-1 letter mass declines from ≈ 0.54 to ≈ 0.12 ($`R^2 = 0.96`$). Global edge density declines (≈ 0.43 → 0.39, $`R^2 = 0.76`$) alongside undirected mean shortest path length (≈ 1.575 → 1.545, $`R^2 = 0.66`$).
- **Recurrent dyad and triad motifs (Supplementary Figure S3C)**: Controlling for edge density ($`q = 0.75`$), recurrent connectivity shows higher proportions of asymmetric dyads (≈ 0.845 → 0.90, $`R^2 = 0.66`$) and feedforward triples (≈ 0.08 → 0.14, $`R^2 = 0.78`$) alongside lower mutual dyads (≈ 0.155 → 0.10, $`R^2 = 0.66`$) and 3-node directed cycles (≈ 0.066 → 0.041, $`R^2 = 0.81`$), offering an exploratory link to non-random cortical microcircuit motifs (Song et al., 2005; Perin, Berger, & Markram, 2011; Brunel, 2016; Reimann et al., 2017) subject to multi-seed and dropout controls.

![Quantitative scaling of weight norms, graph structure, dyad motifs, and triad motifs vs minimal DFA size](paper/figures/main/fig_weight_motifs_3x4.jpg)

**Supplementary Figure S3.** Exploratory scaling of synaptic norms, input drive, and recurrent digraph structure with minimal DFA size (50 mixed vocabularies, $`H = 100`$, seed 1; point color = number of words; black curves = best-fitting monotonic trends with $`R^2`$ inset).

---
# Code

Unified repository for **statistical learning** experiments on synthetic word vocabularies.
The same corpora and analysis pipeline are run with:

- **RNN** — minimal character-level vanilla RNN (NumPy, Karpathy-style)
- **Transformer** — small causal character transformer (PyTorch)

Outputs are organized for side-by-side comparison:

```
experiments/<regime>/
  input.txt              # shared training corpus
  shared/                # trie + DFA (same for RNN and transformer)
  rnn/
    model.npz
    plots/
  transformer/
    model.pt
    plots/
```

## Quick start

```bash
pip install -r requirements.txt
python run_experiments.py --only ten_word_overlap_s --smoke
```

Remove `--smoke` for full training (15k steps, ~minutes per model).

## Run one model only

```bash
python run_experiments.py --only ten_word_overlap_s --models rnn
python run_experiments.py --only ten_word_overlap_s --models transformer
```

## Available regimes

Same word vocabularies as the original RNN repo (`task.py`):

| Folder | Words | Notes |
|--------|-------|-------|
| `ten_word_overlap` / `_s` | 10 × 3-letter | Primary demo |
| `ten_four_letter_overlap` / `_s` | 10 × 4-letter | Longer words |
| `six_word_overlap` / `_s` | 6 words | Smaller vocab |
| `twelve_word_overlap` / `_s` | 12 words | Mixed overlap |
| `sixteen_word_overlap` / `_s` | 16 words | Largest default |

`_s` variants insert spaces between words.

## Visualization

The RNN uses hidden-state geometry plots (`visualize.py --model-type rnn`).

The transformer uses **representation-specific** analysis: token embeddings, position
embeddings, block input, per-layer Q/K/V, attention weights, and block output (pre-`lm_head`)
are plotted separately — not as a single “hidden state.”

```bash
python visualize.py --exp ten_word_overlap_s --model-type rnn
python visualize.py --exp ten_word_overlap_s --model-type transformer
```

RNN-only plots (weight matrices, recurrent vector field) are skipped for the transformer.

## Repository layout

```
task.py              # Corpus generator (shared)
experiment.py        # Per-regime hyperparameters + directory layout
run_experiments.py   # Train + visualize both models
visualize.py         # Shared analysis (RNN plots + transformer adapter)
vocab_diagrams.py    # Trie + minimal DFA
readme_figures.py    # Numbered README figure names

rnn/
  min_char_rnn.py    # Vanilla RNN training
  rnn_dyn.py         # RNN dynamics helpers

transformer/
  model.py           # Minimal causal transformer
  train.py           # Character-level training
  adapter.py         # Extract Q/K/V, embeddings, attention for analysis
  viz_repr.py        # Representation-specific transformer plots
  data_char.py       # Char encoding / batching
```

## Code references

- Karpathy minimal char-RNN: https://gist.github.com/karpathy/d4dee566867f8291f086
- Source repos merged from [rnn](https://github.com/Raneem-mahajne/rnn) and [creating_transformer](https://github.com/Raneem-mahajne/creating_transformer) (`statistical_learning` branch).
