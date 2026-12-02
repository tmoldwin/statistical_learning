# A Recurrent Network Theory of Statistical Learning: Active Minimal Automata, Fading Prefix Echoes, and Dimensionality Scaling

> Working manuscript draft ([PDF](paper/draft.pdf) Â· [LaTeX](paper/draft.tex) Â· [Markdown](paper/draft.md) Â· [HTML](paper/draft.html)) Â· ELSC Annual Retreat 2026 Poster: [PDF](poster/poster.pdf) Â· [HTML](poster/index.html)

**Toviah Moldwin, Raneem Mahajne, and Idan Segev**  
Edmond and Lily Safra Center for Brain Sciences, The Hebrew University of Jerusalem

---

## Highlights

- Next-character RNNs actively maintain the **minimal DFA** at the high-variance surface of population activity.
- A controlled real-English cross shows that **neural dimensionality**, unit decorrelation, and capacity scale **purely with minimal DFA size**, remaining invariant to a 4× increase in prefix-tree (trie) size.
- **Learning speed** scales with **both** minimal DFA size (6×) and trie / word count (7.6×).
- Below the surface, irrelevant **trie distinctions** are not actively protected; they survive as capacity- and distance-limited **fading echoes** alongside past-word history, decaying across 6-letter shared English middles (`-pressi-`) and tighter hidden sizes.
- On short words with ample capacity, those fading echoes span the whole word, making current letter, start position, and whole-word identity linearly readable up to the causal trie ceiling "for free."

---

## Abstract

When we listen to speech, words run together without pauses, yet infants and adults quickly learn where words begin and end—a process called statistical learning. Classic theories split into two camps: *transitional-probability models* mark boundaries wherever the next sound becomes hard to predict, whereas *chunking, cohort, and Bayesian lexicon models* track distinct partial and whole words. Here, we test what a simple recurrent neural network (RNN) trained solely on next-character prediction actually builds across five sets of **real English vocabularies**, contrasting the maximally compressed **minimal deterministic finite automaton (minimal DFA)** against the lossless **prefix tree (trie)**. We find a sharp functional dissociation between **active predictive state** and **passive fading memory**. At the high-variance **surface** of population activity (top principal components and output readout), networks organize cleanly around the **minimal DFA**—clustering distinct prefixes that share identical legal continuations (within-DFA cosine ≈ 0.68–0.85 vs. ≈ 0.00 between states) and anchoring recurring word loops to a shared boundary hub. Across 50 mixed-length English vocabularies ($`H = 100`$, DFA 4–49), learning time ($`R^2 = 0.92`$), unit decorrelation ($`\langle\lvert r\rvert\rangle`$: 0.38 → 0.19), dimensionality expansion, and near-orthogonal state packing all scale with automaton complexity. Crucially, because DFA size and trie size covary in random vocabularies ($`r = 0.95`$), we designed a **controlled five-vocabulary real-English cross** varying minimal DFA size 4× (`13 → 25 → 49`) at fixed trie size (`60`) and varying trie size 4× (`30 → 60 → 120`) at fixed minimal DFA size (`25`). This cross reveals a clean double dissociation: **network dimensionality** (participation ratio `6.3 → 13.3`, $`d_{90}`$ `8.4 → 20.2`), unit decorrelation, and capacity limits scale **purely with minimal DFA size**—remaining completely flat across a 4× jump in trie size (`PR = 8.4 → 7.6 → 8.4`, $`d_{90} = 12.0 \to 11.8 \to 12.2`$)—whereas **learning time** scales with **both** minimal DFA size (6.0×) and trie / word count (7.6×). Finally, squeezing hidden capacity ($`H = 6`$–$`100`$) and stretching shared middles in a 14-word real-English vocabulary (`-ight-` and `-pressi-`, 4–6 shared letters) show what lives **below the surface**: while the task-relevant minimal-DFA track stays locked at `1.00` across all 6 shared letters, task-irrelevant trie distinctions (`ex-`/`im-`/`op-`) and previous-word history both decay with distance and tighter capacity. Consequently, whole-word identity and word-position readouts on short words require no dedicated lexical slots—they follow straightforwardly up to the causal trie ceiling whenever words finish before the fading prefix echo decays.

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

**Figure 1A** compares the trie and minimal DFA on two real-English vocabularies matched on word count ($`N = 3`$) and lengths (3, 4, 4): `bat, bake, bank` compresses 8 trie states into a 6-state minimal DFA with one accept hub, whereas `hat, hate, late` compresses 9 trie states into an 8-state minimal DFA with two completion nodes because `hat` is nested inside `hate`.

![Prefix trees and minimal DFAs of matched vocabularies, Elman RNN and BPTT training setup, and unsupervised acquisition on the seven-word lexicon](paper/figures/demo/fig01_dfa_rnn_learning_c3_v2.jpg)

**Figure 1.** Theoretical framework, model architecture, and unsupervised word acquisition. **A:** Unfolded **prefix trees (tries)** (top) directly above **minimal deterministic finite automata (minimal DFAs)** (bottom, nodes color-matched by minimal-DFA equivalence class) for two vocabularies matched on word count ($`N = 3`$) and word lengths (3, 4, and 4). Vocabulary A (`bat`, `bake`, `bank`; left) merges 8 trie prefixes into 6 minimal-DFA states with one shared accept hub, whereas Vocabulary B (`hat`, `hate`, `late`; right) merges 9 trie prefixes into 8 minimal-DFA states with two completion nodes because `hat` is nested inside `hate`. Colors in the sample streams show word identity for visualization; no boundaries are given during training. **B:** Single-layer Elman RNN architecture (top) and sliding-window truncated BPTT training setup (bottom), trained solely by next-character cross-entropy loss with no spaces or word labels. **C:** Training and validation cross-entropy per character (blue, green; left axis) alongside out-of-vocabulary error (dashed orange) and total-variation distance from the uniform training word distribution ($`\mathrm{TV}(P_{\text{gen}}, U)`$, dotted indigo; right axis) during free generation on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1; top), with sample text generated before training (red = invalid) versus after training (green = valid vocabulary words across all three endings; bottom).

This formal contrast raises three specific questions that structure our investigation:

1. **Surface vs. below the surface:** In an unsegmented stream, does a predictive RNN collapse onto the minimal DFA, or does it preserve the full trie below the high-variance surface?
2. **Complexity scaling:** Does **learning difficulty** and **network dimensionality** (number of active dimensions, unit decorrelation, orthogonal packing) scale with **minimal DFA size** or **trie size**?
3. **Active maintenance vs. passive fading memory:** When trie distinctions *are* readable below the surface, is the network actively maintaining the trie—or are irrelevant prefix distinctions simply passive fading echoes that collapse toward the minimal DFA when hidden capacity shrinks or shared middles lengthen?

---

## 2. Computational Framework and Methods

### 2.1 Unsegmented streams, tries, and minimal DFAs

Each stream was generated by concatenating uniformly sampled words from a finite real-English vocabulary $`\mathcal{V}`$ with no spaces or boundary markers. For every vocabulary, we constructed both its unfolded **prefix tree (trie)** (one node per unique non-empty partial word $`w_{1:i}`$) and its exact **minimal DFA** $`\mathcal{M}_{\min}(\mathcal{V})`$ (state set $`\mathcal{Q}_{\min}`$) by looping every completed word back to the root and applying Hopcroft minimization. At each character step $`t`$, our primary ground-truth targets are the **minimal DFA state** ($`s_t \in \mathcal{Q}_{\min}`$) and the **trie / prefix state** ($`p_t = w_{1:i}`$). In our final corollary analysis (Section 3.6), we also evaluate the four derived lexical labels—current character ($`c_t`$), word identity ($`w_t`$), position from beginning ($`p_t^{\rightarrow}`$), and position from end ($`p_t^{\leftarrow}`$)—all of which follow causally from $`p_t`$.

### 2.2 Experimental vocabularies (all real English)

Because different questions require different lexical controls, we used five targeted real-English vocabulary sets:

1. **Diagnostic 7-word lexicon** (`seven_word_c3_demo_ns`; DFA 9, Trie 23): `ate, cat, hat, plate, plum, slate, slum` (lengths 3–5; 10 letters). Tests surface minimal-DFA geometry versus deeper trie readout (**Figures 1–3**).
2. **Small trajectory lexicons** (DFA 8, 15, 23; Trie 9, 18, 28): 3-word (`bat, pan, jar`), 4-word (`bet, sake, gleam, cement`), and 6-word (`ban, hate, mine, steam, faster, talent`) vocabularies. Visualizes closed-loop word trajectories anchored to a boundary hub (**Figure 4**).
3. **50 mixed-length English vocabularies** (`mixed_vocab_dfa_ns`; DFA 4–49, Trie 4–125, $`r = 0.95`$): random draws of 1–25 words from an 80-word English bank (20 each of lengths 3–6). Maps observational scaling of learning speed, dimensionality, unit decorrelation, and corollary lexical readouts (**Figures 5, 11**).
4. **Controlled 5-vocabulary real-English cross** (`dfa_vs_trie_cross_snap_ns`): five 5-letter vocabularies spanning an exact 1× / 2× / 4× cross in (DFA, Trie) space—horizontal arm varying minimal DFA at fixed Trie = 60 ($`N = 12`$ words: `dfa13_trie60`, `dfa25_trie60`, `dfa49_trie60`), and vertical arm varying Trie at fixed minimal DFA = 25 (matched alphabet 19–20: `dfa25_trie30`, `dfa25_trie60`, `dfa25_trie120`). Causally separates minimal DFA size from trie size for learning speed, dimensionality, and capacity (**Figures 6–7, S1**).
5. **Capacity sweep and long-shared-middle real English** (`h_sweep_snap_ns` and `eng_ight_press`): (a) four vocabularies from Set 3 (8, 13, 16, and 23 words; DFA 22, 25, 32, 38) swept across $`H \in \{6..100\}`$ (**Figures 8, S2**), and (b) a 14-word real-English vocabulary combining a 4-letter shared middle (`-ight-`: `fights, nights, sights; lightly, rightly, tightly; brighten, frighten`) and a 6-letter shared middle (`-pressi-`: `expression, impression, oppression; depressive, repressive, suppressive`; DFA 42, Trie 114), directly separating active DFA maintenance from passive fading prefix echoes (**Figures 9–10**).

### 2.3 Recurrent neural network architecture and training

All main experiments trained single-layer Elman RNNs (**Figure 1B**):

```math
\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h), \qquad \hat{\mathbf{p}}_{t+1} = \mathrm{softmax}(W_{\text{out}}\mathbf{h}_t + \mathbf{b}_y)
```

where $`\mathbf{x}_t \in \{0,1\}^{\lvert\Sigma\rvert}`$ is the one-hot current letter and $`\mathbf{h}_t \in (-1,1)^H`$ is the hidden state. Models were trained with NumPy/Adagrad and truncated BPTT to minimize next-character cross-entropy loss with mild $`L_2`$ weight decay ($`\lambda = 10^{-4}`$). Training configs per dataset:
- **Diagnostic 7-word lexicon:** $`H = 50`$, 6 seeds, dropout $`p = 0.10`$, window 20.
- **50 mixed-length vocabularies:** $`H = 100`$, seed 1, dropout $`p = 0.25`$, learning rate 0.04–0.10.
- **Controlled 5-vocabulary cross:** **identical** hyperparameters across all five vocabularies ($`H \in \{32, 100\}`$, 5 seeds each, 100,000-char stream, window 20, learning rate 0.05, dropout $`p = 0.25`$, `min_checkpoint_iter = 100`, weight snapshots saved every checkpoint) for an exact apples-to-apples speed and dimensionality comparison.
- **$`H`$-sweep & `eng_ight_press`:** $`H \in \{6, 8, 12, 16, 24, 32, 50, 100\}`$ (or $`8`$–$`100`$ for `eng_ight_press`), 3 seeds each, weight snapshots saved throughout training.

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

Aligning hidden-unit activity above next-character predictions (**Figure 2**) shows how the network implements prediction online relative to the vocabulary's unfolded prefix tree (**Figure 2A**) and compressed minimal DFA (**Figure 2B**). Inside deterministic stems, probability locks near 1.0; at branching prefixes (`pl`, `sl`), probability splits 50/50 between `a` and `u`; and at every word completion—across 3-, 4-, and 5-letter words—probability spreads evenly across all valid word-starting letters (**Figure 2C**). Averaging hidden activity by partial word across all 23 unique prefixes reveals crisp blocks aligned directly to minimal-DFA states in biclustered activations and averaged predictions (**Figure 2D**), grouping `{p, s}`, `{c, h}`, `{pl, sl}`, `{ca, ha}`, `{pla, sla}`, `{plu, slu}`, `{at, plat, slat}`, and all seven completed words into a shared word-boundary accept hub.

![Prefix tree, minimal DFA, and aligned sequential and prefix-condensed hidden activations and predictions on the seven-word lexicon](paper/figures/demo/fig02_dfa_act_prob_c3_v4.jpg)

**Figure 2.** Prefix tree (trie), minimal DFA, and aligned hidden-unit activity and next-character predictions on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1). **A:** Unfolded prefix tree (trie; 23 unique prefixes, colored by minimal-DFA equivalence class). **B:** Color-matched minimal DFA (9 states), showing prefix branching (`pl`/`sl` → `-ate` vs. `-um`) and cross-length suffix merging (`a`/`pla`/`sla` → `t` → `e`, `plu`/`slu` → `m`, `ca`/`ha` → `t`) into a shared accept hub. **C:** Sequential stream excerpt (`plum plate cat hat ate slum slate`): hierarchically clustered hidden activations (top) aligned above next-character probability distributions $`P(x_{t+1} \mid x_{1:t})`$ (bottom; red dots = actual next letter; tick color = minimal DFA state). **D:** Prefix-condensed activity averaged across all 23 unique partial words (top) aligned above matching averaged predictions (bottom).

Inspecting the prefix-by-prefix correlation matrix (**Figure 3A**), the **surface** 2D PCA geometry (top 2 PCs, 45.5% of variance; **Figure 3B**), and **deeper** population dimensions (**Figure 3C–E**) reveals a clean representational split:
- **At the surface (correlation blocks and top 3–4 PCs):** Partial words sharing the same minimal DFA state form crisp positive correlation blocks (**Figure 3A**) and tight, nearly orthogonal islands in 2D PCA (**Figure 3B**; `minimal DFA, distinct prefixes` cosine = 0.68 vs. `between-state` = 0.04; **Figure 3C**), allowing linear DFA readout to saturate at `1.00` within just **3–4 PCs** (or ~8 random units; **Figure 3D–E**).
- **Below the surface (PCs 5–50):** Distinct prefixes sharing the same minimal DFA state do *not* collapse to a single point—repeats of the exact same prefix align even more tightly (`prefix (trie), exact repeats` cosine = 0.94), and linear readout of the full unmerged **trie state** climbs steadily across lower-variance dimensions to **`0.90`** at full $`H = 50`$ (`+0.50` above its `0.40` DFA-only oracle).

![Prefix correlation matrix, surface minimal-DFA geometry and cosine alignment vs deeper trie decoding on the 7-word diagnostic lexicon](paper/figures/demo/fig03_pca_and_decoding_c3_v5.jpg)

**Figure 3.** Prefix correlation geometry, surface minimal-DFA clustering, and deeper trie readouts on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1). **A:** Pairwise Pearson correlation matrix of averaged hidden states across all 23 unique partial words (tick color = minimal DFA state), showing crisp blocks aligned with minimal DFA states across words, lengths, and endings. **B:** 2D PCA of all 23 averaged prefix states (PC1: 24.8%, PC2: 20.7%) annotated by prefix and colored by minimal DFA state. **C:** Single-timestep pairwise cosine similarity comparing exact **prefix (trie)** repeats (`0.94` within vs. `0.11` between) against distinct prefixes sharing the same **minimal DFA state** (`0.68` within vs. `0.04` between). **D–E:** Chance-corrected linear decoding of minimal DFA state (blue) versus prefix / trie state (indigo) from top-$`k`$ PCs (**D**) and random subsets of $`k`$ units (**E**; mean ± s.d., 15 draws; `★` = full $`H = 50`$; dashed line = DFA-only oracle for trie, `0.40`). Minimal DFA saturates in 3–4 PCs, whereas trie state climbs across deeper dimensions to `0.90`.

Over time during free generation on three small mixed-length vocabularies (**Figure 4**; 3-word DFA 8, 4-word DFA 15, 6-word DFA 23; two seeds), each word unfolds as a highly reproducible directed loop (`within-word trajectory cosine = 0.97–1.00` vs. `0.14–0.35` between words) leaving from and returning to a shared word-boundary accept hub, conserved across random initializations.

![Seed-paired averaged prefix states and closed-loop trajectories with trajectory-similarity insets across DFA 8, 15, and 23](paper/figures/demo/fig04_seed_paired_4x3_insets_v3.jpg)

**Figure 4.** Words as reproducible loops anchored to a shared word-boundary hub across three small real-English vocabularies: 3 words (`bat, pan, jar`; DFA 8), 4 words (`bet, sake, gleam, cement`; DFA 15), and 6 words (`ban, hate, mine, steam, faster, talent`; DFA 23), for Seed 1 (**A**) and Seed 2 (**B**). Top rows: averaged prefix states (large dots) over individual-repeat clouds (small dots; dark teal = completed word / accept hub). Bottom rows: 160-step closed-loop rollouts in the same PCA plane, with insets comparing time-normalized full-space trajectory cosine similarity for same (`0.97–1.00`) versus different (`0.14–0.35`) words.

This initial phenomenon poses two sharp questions: **(1)** As vocabularies grow, does learning difficulty and neural dimensionality scale with **minimal DFA size** or **trie size**? And **(2)** is the below-the-surface trie readout in **Figure 3B** an actively maintained representation, or simply a passive fading echo that survives because these words are only 3–5 letters long and $`H = 50`$ is generous?

---

### 3.2 Observational scaling across 50 mixed-length English vocabularies

**Vocabulary:** *50 random mixed-length English vocabularies (1–25 words of lengths 3–6 from an 80-word bank; DFA 4–49, Trie 4–125; $`H = 100`$, seed 1).*

Across all 50 vocabularies, learning time, population dimensionality, unit decorrelation, and orthogonal state packing scale smoothly with automaton complexity (**Figure 5**):
- **Learning speed (Figure 5A–C):** Training steps to reach ≤ 3% word error scale strongly with minimal DFA size ($`\log_{10}\text{iterations}`$ vs. DFA states: $`R^2 = 0.92`$, rising from ~300 steps to ~25,000 steps).
- **Dimensionality expansion via unit decorrelation (Figure 5D–E, G):** Larger vocabularies flatten the closed-loop PCA variance spectrum (from 3–5 active PCs to 15–20+ PCs) as individual hidden units break out of synchronous bands into independent time courses, driving mean absolute unit correlation $`\langle\lvert r\rvert\rangle`$ smoothly down from `0.38` to `0.19` across all 50 vocabularies (**Figure 5E, G**).
- **Near-orthogonal state packing (Figure 5F):** Distinct prefixes sharing the same **minimal DFA state** stay tightly aligned (`within-DFA` cosine ≈ 0.70–0.85), while cosine *between* distinct DFA states rises from negative values (≈ −0.38) toward zero (≈ +0.05)—packing states into roughly perpendicular directions, mirroring orthogonalized state machines in hippocampus (Sun et al., 2025).

![Scaling of acquisition curves, dimensionality, activation rasters, minimal-DFA cosine geometry, and unit decorrelation across 50 mixed vocabularies](paper/figures/compare/fig_mixed_scaling_and_geom_v9.jpg)

**Figure 5.** Observational scaling across 50 mixed-length English vocabularies ($`H = 100`$, seed 1). **A:** $`\log_{10}`$ training steps to ≤ 3% word error vs. minimal DFA size ($`R^2 = 0.92`$). **B–C:** Validation cross-entropy and word-error learning curves colored by DFA size. **D:** Closed-loop PC variance spectra. **E:** Representative 100-step hidden-unit activity rasters from DFA 4 to DFA 49 showing progressive unit decorrelation. **F:** Minimal-DFA population cosine geometry: within-DFA cosine across distinct prefixes (left), between-DFA cosine shifting toward near-orthogonality (center), and $`\Delta\cos`$ (right). **G:** Mean absolute unit correlation $`\langle\lvert r\rvert\rangle`$ across all 50 vocabularies vs. DFA size.

**The scaling confound:** Because these 50 vocabularies were sampled randomly, **minimal DFA size and trie size are tightly correlated ($`r = 0.95`$)**. Partial correlation on acquisition time suggests both trie size ($`\text{partial } r = +0.67, p = 1.1 \times 10^{-7}`$) and minimal DFA size ($`\text{partial } r = +0.38, p = 0.007`$) contribute—which calls for a direct controlled test separating the two.

---

### 3.3 Controlled real-English cross: Dimensionality tracks Minimal DFA purely, while learning speed tracks both

**Vocabulary:** *Controlled 5-vocabulary real-English cross (`dfa_vs_trie_cross_snap_ns`; all 5-letter everyday words, identical hyperparameters, 5 seeds each at $`H = 100`$ and $`H = 32`$, with training snapshots):*
- *Horizontal arm — **Vary Minimal DFA 1× → 2× → 4× at fixed Trie = 60** (exact same $`N = 12`$ words, length 5, entropy 0.717 bits/char):* `dfa13_trie60` (DFA 13: 3 rhyming families × 4), `dfa25_trie60` (DFA 25: 6 pairs; shared center), `dfa49_trie60` (DFA 49: 12 unmerged words).
- *Vertical arm — **Vary Trie 1× → 2× → 4× at fixed Minimal DFA = 25** (matched alphabet 19–20):* `dfa25_trie30` (Trie 30: 6 unmerged words), `dfa25_trie60` (Trie 60: 12 words; shared center), `dfa25_trie120` (Trie 120: 27 rhyming words across 5 families).

Disentangling DFA size from trie size produces a striking **double dissociation** (**Figures 6–7**; full $`H = 32`$ curves in **Supplementary Figure S1**):

1. **Network dimensionality, unit decorrelation, and capacity scale *purely* with minimal DFA size—zero dependence on trie size.**
   - Holding **minimal DFA fixed at 25** while quadrupling **trie size from 30 to 120** (from 6 words to 27 words) leaves the final cumulative PCA variance spectrum **virtually identical** (**Figure 6C**, bottom; all three curves superimpose). At $`H = 100`$, effective dimension stays flat ($`\mathrm{PR} = 8.4 \to 7.6 \to 8.4`$; $`d_{90} = 12.0 \to 11.8 \to 12.2`$) and unit correlation barely moves ($`\langle\lvert r\rvert\rangle = 0.26 \to 0.27 \to 0.24`$). The exact same invariance holds at $`H = 32`$ ($`\mathrm{PR} = 8.5 \to 8.7 \to 8.2`$; $`d_{90} = 10.0 \to 10.8 \to 10.0`$; **Figure 7**).
   - Holding **trie fixed at 60** (exact same word count, length, and per-character entropy) while quadrupling **minimal DFA from 13 to 49** causes the PCA variance curves to fan out widely (**Figure 6C**, top): effective dimension **more than doubles** ($`\mathrm{PR} = 6.3 \to 7.6 \to 13.3`$ at $`H=100`$; `7.5 → 8.7 → 13.7` at $`H=32`$), $`d_{90}`$ rises from `8.4 → 20.2`, unit correlation drops sharply ($`\langle\lvert r\rvert\rangle = 0.30 \to 0.19`$ at $`H=100`$; `0.24 → 0.16` at $`H=32`$), and between-DFA cosine shifts cleanly toward orthogonal packing (**Figure 7**).
   - Tracking $`\mathrm{PR}`$ over training snapshots (**Figure 6B**) reveals a two-phase trajectory: every network first compresses from random initialization down to ~2–4 dimensions, then expands to the exact dimensionality required by its **minimal DFA**.
   - Capacity limits follow the same rule: at $`H = 32`$, `dfa25_trie120` (27 words, Trie 120) still solves 5/5 seeds (`96.5%` mean accuracy), whereas `dfa49_trie60` (only 12 words, half the trie, double the DFA) hits capacity limits (only 1/5 seeds reaches ≤ 3% error).

2. **Learning speed scales with *both* minimal DFA size and trie / word count.**
   - At $`H = 100`$ (5/5 solved on every vocabulary), quadrupling minimal DFA at fixed trie slows acquisition **6.0×** (`930 → 1,830 → 5,550` steps; **Figure 6A**, top), and quadrupling trie / word count at fixed minimal DFA slows acquisition **7.6×** (`1,120 → 1,830 → 8,470` steps; **Figure 6A**, bottom; same pattern at $`H = 32`$, **Figure 7**).
   - Mechanistically, larger minimal DFAs slow learning because the network must carve out and orthogonalize more predictive states, whereas larger tries at fixed DFA slow learning because more distinct start letters (and 4.5× less frequent individual words) must be routed into those same 25 DFA states—requiring longer training without recruiting any additional neural dimensions.

3. **Surface vs. below-the-surface readouts (Figure 6D):** Minimal DFA hits `1.00` within **5–8 PCs** for all five vocabularies at both $`H = 100`$ and $`H = 32`$. By contrast, trie readout stays well below 1.0 in the top PCs, reaching `0.85–0.92` at full $`H = 100`$ and dropping to **`0.65`** at full $`H = 32`$ on the heavy-merging vocabularies (`dfa13_trie60` and `dfa25_trie120`; **Supplementary Figure S1**).

![Controlled real-English cross at H=100 showing learning curves, dimensionality over training, PCA spectrum, and surface vs deeper PCs](paper/figures/compare/fig_dfa_vs_trie_cross_h100.jpg)

**Figure 6.** Controlled 5-vocabulary real-English cross separating minimal DFA size from trie size ($`H = 100`$, mean ± s.e.m. across 5 seeds; identical training hyperparameters). **Top row:** Varying minimal DFA `13 → 25 → 49` at fixed Trie = 60 ($`N = 12`$ five-letter words, fixed entropy/char). **Bottom row:** Varying trie `30 → 60 → 120` at fixed minimal DFA = 25 (matched alphabet 19–20). **A:** Free-generation word-accuracy learning curves (dashed line = 97% criterion). **B:** Effective dimensionality ($`\mathrm{PR}`$) across training snapshots. **C:** Final cumulative PCA variance spectra (dashed line = 90%; legend gives mean $`\mathrm{PR}`$ and unit correlation $`\langle\lvert r\rvert\rangle`$). Curves fan out sharply with DFA size (top) but superimpose identically across a 4× jump in trie size (bottom). **D:** Surface vs. deeper linear decoding of minimal DFA (solid) and trie state (dashed) across top-$`k`$ PCs.

![Head-to-head summary of DFA scaling vs Trie scaling across H=100 and H=32](paper/figures/compare/fig_dfa_vs_trie_cross_summary.jpg)

**Figure 7.** Head-to-head comparison of 1× → 2× → 4× scaling along minimal DFA (red, fixed Trie = 60) versus trie size (purple, fixed DFA = 25) at both $`H = 100`$ (solid circles) and $`H = 32`$ (dashed squares; mean ± s.e.m., 5 seeds). Steps to ≤ 3% word error scale steeply with both DFA and trie, whereas effective dimensionality ($`\mathrm{PR}`$), unit decorrelation ($`\langle\lvert r\rvert\rangle`$), and between-DFA cosine scale selectively with minimal DFA size.

---

### 3.4 Capacity pressure discards irrelevant history over training ($`H`$-sweep)

**Vocabulary:** *4 mixed-length English vocabularies from Set 3 (8, 13, 16, and 23 words; DFA 22, 25, 32, and 38; lengths 3–6) swept across $`H \in \{6, 8, 12, 16, 24, 32, 50, 100\}`$, 3 seeds each, with training snapshots (`h_sweep_snap_ns`).*

If dimensionality tracks only the minimal DFA, why did the full trie stay near `0.90–0.99` on short 3–6 letter words at $`H = 100`$? Sweeping hidden size $`H`$ from 100 down to 6 and tracking snapshots over training reveals how irrelevant history behaves (**Figure 8**):
- **Order of learning:** Current letter (`k = 0`) emerges first (~10 iterations), followed by minimal DFA and trie state (~$`10^2`$–$`10^3`$), and finally free-generation word accuracy.
- **Irrelevant past letters peak early, then decay:** Across every vocabulary and $`H`$, decoding of letters 2–8 steps back climbs early during training (as recurrent weights grow) and then **drops sharply** once words are learned—showing active discarding of task-irrelevant history. Smaller $`H`$ discards more aggressively.
- **Partial trie merging at tight capacity:** At large $`H`$ ($`\ge 32`$), the trie readout hugs the DFA readout near `1.00`. At smaller $`H`$ ($`\le 16`$), trie readout peels away (`0.75–0.90`) while DFA stays near `1.00`—most cleanly on the 8-word vocabulary, which merges the trie while still solving the task. Moreover, even at small $`H = 6`$–$`12`$, direct state decoding still beats the best state estimate built from the network's own soft per-letter probabilities by up to `0.13–0.20` (**Supplementary Figure S2**), confirming the hidden state encodes predictive states directly rather than acting as a naive letter buffer.

![Learning curves across H=6 to 100 on 4 mixed English vocabularies showing word accuracy, DFA, trie, and k-back letter decay](paper/figures/compare/fig_h_sweep_learning_curves.jpg)

**Figure 8.** Learning curves across hidden sizes $`H \in \{6..100\}`$ on four mixed-length English vocabularies (8, 13, 16, and 23 words; DFA 22–38; mean over 3 seeds). Column 1 shows free-generation word accuracy across all $`H`$; columns 2–5 ($`H = 8, 16, 32, 100`$) track linear decoding of current letter and letters 1–8 back (viridis colorbar), minimal DFA state (red), trie state (pink), and word accuracy (dashed black) across training snapshots. Irrelevant old letters peak early and decline as words are learned, with stronger pruning and DFA–trie separation at smaller $`H`$.

Even here, however, the short 3–6 letter words carry a structural confound: their minimal DFA is already ~92% determined by just 1 letter back and ~100% by 2 letters back, and words end before a 2–4 step fading echo can die out.

---

### 3.5 Long shared English middles cleanly separate active minimal DFA from passive fading prefix echoes

**Vocabulary:** *14-word real-English long-shared-middle vocabulary (`eng_ight_press`, lengths 6–10, DFA = 42, Trie = 114; $`H \in \{8, 12, 16, 24, 32, 50, 100\}`$, 3 seeds each, with training snapshots), combining two families with different lengths, middles, and suffixes:*
- *`-ight-` family (4-letter shared middle; 3 tracks):* `fights, nights, sights` (`-s`); `lightly, rightly, tightly` (`-ly`); `brighten, frighten` (`-en`).
- *`-pressi-` family (6-letter shared middle; 2 tracks):* `expression, impression, oppression` (`-on`); `depressive, repressive, suppressive` (`-ve`).

To solve this stream, the minimal DFA *must* remember which suffix track a word belongs to across **4 to 6 identical middle letters** (2-letter window oracle for DFA is only ~0.70, reaching 1.0 only at 5–7 letters back), while multiple prefixes sharing the same ending (`ex-`/`im-`/`op-`, `de-`/`re-`/`sup-`, `f-`/`n-`/`s-`, `l-`/`r-`/`t-`) merge in the minimal DFA. Mixing two distinct word families of different lengths also eliminates fixed-length periodicity artifacts.

All 3/3 seeds solved the vocabulary at $`H = 16, 32, 50,`$ and $`100`$. Evaluating our three **statistically independent** readouts letter-by-letter across the shared middles (**Figure 9**) delivers a crystal-clear dissociation:

- **DFA track (red — needed to predict the suffix):** Locked flat at **`1.00`** across every single letter of both `-ight-` and `-pressi-`, at every solved hidden size ($`H = 16, 32, 50, 100`$).
- **Merged prefix within track (pink — trie-only, not needed):** Stays near `1.00` for only the first **2–3 letters** (`pre, p, r` or `pre, i, g, h`), and then **decays steadily** across the longer 6-letter `-pressi-` middle—dropping to **`0.43–0.63`** by the suffix even at $`H = 100`$ (and `0.51` at `'i'` for $`H = 16`$).
- **Previous word (blue — past history, not needed):** Starts weakly at `pre` (`0.12–0.32`) and decays smoothly to **`0.02–0.05`** (chance) by the middle of the word.

![Within-word decomposition across -ight- and -pressi- showing DFA track locked at 1.0 while merged prefix and previous word fade](paper/figures/compare/fig_eng_long_memory_what_is_encoded.jpg)

**Figure 9.** What solved RNNs actively maintain versus passively forget across shared English middles (`eng_ight_press`; $`H = 16, 32, 50, 100`$; mean ± min–max across 3/3 solved seeds). At each aligned position (`pre` = last prefix letter, middle letters `i-g-h-t` or `p-r-e-s-s-i`, `suf` = first diverging suffix letter), three statistically independent readouts are decoded (`0` = chance, `1` = perfect): **DFA track** (red, needed for suffix), **merged prefix within the same track** (pink, trie-only and irrelevant to prediction), and **previous word** (blue, irrelevant past history). DFA track remains pinned at `1.00` across all 6 shared letters, whereas irrelevant trie distinctions fade steadily after 2–3 steps—right alongside previous-word history.

Tracking these exact three independent readouts **over training snapshots** at the decision bottleneck (`'t'` in `-ight-`, `'i'` in `-pressi-`; **Figure 10**) confirms the developmental mechanism with zero iteration-0 artifact (all curves start cleanly near `0.0`):
- **DFA track (red)** climbs to **`1.00`** right before free-generation **word accuracy (dashed black)** solves the task (~0.98).
- **Merged prefix (pink)** on the 6-letter `-pressi-` middle **peaks early** during training (reaching ~0.85–0.90 around iter 100–500 at $`H = 32, 50`$) and then **declines** as word accuracy converges, while **previous word (blue)** stays near `0.0`.

![Bottleneck learning curves over training for eng_ight_press showing DFA climbing to 1.0 while merged prefix peaks and drops](paper/figures/compare/fig_eng_long_memory_learning_curves.jpg)

**Figure 10.** Training dynamics at the decision bottleneck of `eng_ight_press` (last shared middle letter: `'t'` for `-ight-`, top; `'i'` for `-pressi-`, bottom; mean across 3 seeds). Left: word accuracy across all $`H \in \{8..100\}`$. Columns 2–5 ($`H = 16, 32, 50, 100`$): DFA track (red), merged prefix within track (pink), previous word (blue), and word accuracy (dashed black). All curves start cleanly near `0.0` at iteration 0; DFA climbs to `1.00` ahead of behavioral mastery while irrelevant trie distinctions peak early and decline on the longer `-pressi-` middle.

Together, **Figures 8–10** explain why short English words looked like a "lossless trie" at $`H = 100`$: **the RNN only actively maintains the minimal DFA**. Irrelevant prefix distinctions survive for ~2–3 steps as passive fading echoes—long enough to span a 3–5 letter word at high $`H`$, but fading steadily across 6-letter shared middles and collapsing even faster under tight capacity.

---

### 3.6 Corollary: Why word identity and word-position readouts emerge "for free" on short words

**Vocabulary:** *50 mixed-length English vocabularies (Set 3; lengths 3–6; $`H = 100`$).*

Because knowing the exact prefix (trie state) deterministically specifies current character, start-aligned position, and (at word completion) whole-word identity, **any vocabulary short enough for the fading trie echo to survive below the surface automatically makes these derived lexical features linearly readable—without dedicated word slots** (**Figure 11**).

Subtracting each vocabulary's causal **trie oracle** from the PCA linear decoding curves across all 50 mixed-length English vocabularies (**Figure 11**) makes this point directly:
- At the **surface** (top 5 PCs), minimal DFA sits right on `0.0` while whole-word identity sits far below ceiling (`-0.80` to `-0.50`) because different prefixes of the same word visit opposite corners of the DFA loop.
- Reaching into **deeper PCs** (full $`H = 100`$, `★`), because 3–6 letter words end before the fading trie echo decays, **trie state reaches ceiling (`0.0`)**—pulling current character, start-aligned position, position-from-end, and whole-word identity straight up to the causal trie oracle (`0.0`).

![Compact corollary showing all derived lexical features converging to the causal trie ceiling at full H=100 on short words](paper/figures/compare/fig_corollary_trie_readouts.jpg)

**Figure 11.** Corollary on the 50 mixed-length English vocabularies ($`H = 100`$): when words are short (3–6 letters) and capacity is ample, the surviving trie echo pulls all derived lexical readouts—current character, position from beginning, position from end, and whole-word identity—straight up to each vocabulary's causal **trie oracle** (`0.0`, dashed horizontal line; mean ± s.e.m. across `DFA 4–29` and `DFA 29–49`, `★` = full $`H = 100`$ hidden state).

---

## 4. General Discussion

### 4.1 Active minimal DFA plus passive fading echoes: A unified recurrent theory of statistical learning

Classic theories of statistical learning oppose **forward predictability** (Saffran et al., 1996; Aslin et al., 1998) against **stored lexical chunks and cohorts** (Perruchet & Vinter, 1998; Goldwater et al., 2009; Frank et al., 2010; French et al., 2011; Marslen-Wilson, 1987). Our results resolve this tension not by claiming that RNNs store a permanently lossless prefix tree, but through a cleaner mechanistic distinction between **active predictive state** and **passive fading memory**:

1. **What the network actively builds and allocates dimensions to is the minimal DFA.** At the high-variance surface, hidden activity organizes around minimal-DFA equivalence classes and a shared word-boundary hub (**Figures 2–4**). Crucially, our controlled real-English cross (**Figures 6–7**) proves that **neural dimensionality ($`\mathrm{PR}`$, $`d_{90}`$), unit decorrelation, orthogonal state packing, and hidden-unit capacity scale *purely* with minimal DFA size**—remaining completely invariant across a 4× jump in trie size (`30 → 120`, 6 to 27 words) when minimal DFA size is held constant at 25.
2. **What lives below the surface is a capacity- and distance-limited fading echo of recent prefixes.** Irrelevant trie distinctions (different starts sharing the same future) are not actively protected; they decay over training as capacity tightens (**Figure 8**) and fade steadily across 6-letter shared English middles (`-pressi-`) alongside previous-word history, even while the task-relevant DFA track stays pinned at `1.00` (**Figures 9–10**).
3. **Why short words look "lexical" while long shared stems look "minimal."** In short 3–6 letter words at generous capacity ($`H = 100`$), a 2–4 step passive echo spans the entire word—making the trie, start position, and whole-word identity at word end linearly readable right up to the causal trie ceiling (**Figures 3, 11**). When capacity is tight or shared stems are long, that echo dies out and the representation collapses toward the pure minimal DFA.

### 4.2 Biological recurrence, orthogonalized state machines, and classic sequence theory

Recent in vivo calcium imaging in mouse hippocampus showed that sequence learning drives neural populations to decorrelate into an **orthogonalized state machine** whose states point in nearly perpendicular directions (Sun et al., 2025). Our next-character RNNs exhibit a strikingly similar geometric reorganization—unit decorrelation ($`\langle\lvert r\rvert\rangle`$: 0.38 → 0.19), dimensionality expansion, and near-zero between-state cosine—and our controlled cross (**Figures 6–7**) demonstrates specifically that **minimal predictive state count (DFA), not raw trajectory or lexical count (trie), drives this expansion**. Unlike sparse hippocampal "state cells," dense $`\tanh`$ RNNs achieve near-orthogonal population states via distributed mixed selectivity, highlighting an open question about how Hebbian versus error-driven learning rules shape sparse versus distributed state machines across hippocampus and neocortex.

More broadly, our work connects classic SRN studies of finite-state learning and boundary error spikes (Cleeremans et al., 1989; Elman, 1990) and predictive-state theory (Crutchfield & Young, 1989; Littman et al., 2001; Liu et al., 2023; Shai et al., 2024) directly to unsupervised word segmentation and neural population geometry.

### 4.3 Four testable predictions for human behavior and brain recordings

1. **Learning difficulty should depend on both minimal DFA size and lexical branching, whereas neural dimensionality should track minimal DFA size alone:** When word count, length, and trie size are matched (as in `dfa13_trie60` vs. `dfa49_trie60`, **Figures 6–7**), larger minimal DFAs should yield slower learning *and* measurably higher neural population dimensionality / unit decorrelation in auditory cortex and hippocampus (extending Sun et al., 2025). Conversely, adding rhyming words that share existing endings (increasing trie size at fixed DFA) should slow acquisition without expanding neural dimensionality.
2. **Surface minimal-DFA clustering versus deeper fading prefix echoes in neural recordings:** In MEG, ECoG, or large-scale neural recordings during exposure to overlapping artificial languages (Schapiro et al., 2013, 2017; Batterink & Paller, 2017; Henin et al., 2021; Heilbron et al., 2022; Gwilliams et al., 2022), low-dimensional surface activity should cluster by **minimal DFA state**, while full-population decoders on **short words** should still recover unmerged prefixes and derived lexical features up to the trie ceiling (**Figure 11**).
3. **Decay of irrelevant prefix distinctions across long shared stems:** On spoken analogues of our `-pressi-` vocabulary (`expression/impression/oppression` vs. `depressive/repressive/suppressive`), neural decoding of the **future-relevant suffix track** should stay sustained across the entire shared stem, whereas decoding of **future-irrelevant prefix distinctions** within the same track (`ex-` vs. `im-` vs. `op-`) should decay steadily step-by-step across the stem, mirroring the decay of prior-word history (**Figure 9**).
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

### S1. Controlled DFA-vs-Trie cross at tight capacity ($`H = 32`$) and soft letter-memory control

![Controlled real-English cross at H=32 showing identical dimensionality invariance to Trie and stronger Trie compression](paper/figures/compare/fig_dfa_vs_trie_cross_h32.jpg)

**Supplementary Figure S1.** Full learning curves, dimensionality trajectories, PCA variance spectra, and surface-vs-deeper PC readouts for the controlled 5-vocabulary real-English cross at tighter capacity ($`H = 32`$, 5 seeds). Dimensionality remains completely invariant across a 4× jump in trie size (`PR = 8.5 → 8.7 → 8.2`, bottom panel C) while doubling across minimal DFA size (`PR = 7.5 → 8.7 → 13.7`, top panel C), and full-state trie readout drops to `0.65` on the heavy-merging vocabularies while minimal DFA stays at `1.00`.

![Direct state readout vs soft letter-memory baseline across hidden sizes H=6 to 100](paper/figures/compare/fig_h_sweep_state_vs_letters.jpg)

**Supplementary Figure S2.** Direct state decoding from the hidden state (solid) versus the best state prediction obtainable from the network's own soft per-position letter probabilities (dashed; weighting valid letter windows $`w`$ by $`P(s \mid w)\prod_k q_k(w_k \mid \mathbf{h}_t)`$) across $`H \in \{6..100\}`$ on the four mixed-length English $`H`$-sweep vocabularies (mean across 3 seeds). At small $`H`$ (6–12), direct hidden-state decoding exceeds soft letter memory by up to `0.13–0.20` for trie state and `0.08–0.13` for DFA state, confirming that small networks encode states directly rather than acting as naive letter buffers.

---

### S2. Exploratory synaptic weight and recurrent digraph-motif analyses

#### Methods

To explore how learned connectivity co-varies with lexical complexity across the 50 mixed vocabularies ($`H = 100`$, seed 1, dropout $`p = 0.25`$), we measured Frobenius norms ($`\lVert W_{xh}\rVert_F`$, $`\lVert W_{hh}\rVert_F`$, $`\lVert W_{\text{out}}\rVert_F`$), the input-to-recurrent ratio ($`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$), per-unit mean input-drive fraction,

```math
\text{input-drive fraction}_i = \frac{\overline{\lvert W_{xh}\rvert}_i}{\overline{\lvert W_{xh}\rvert}_i + \overline{\lvert W_{hh}\rvert}_i}
```

averaged across hidden units $`i`$, and $`W_{xh}`$ **top-1 letter mass** (the mean across units of $`\max_j \lvert W_{xh,ij}\rvert / \sum_{j'} \lvert W_{xh,ij'}\rvert`$). Recurrent digraph metrics were computed on off-diagonal $`\lvert W_{hh}\rvert`$ under two thresholds: (i) a **mean threshold** ($`\lvert W_{hh,ij}\rvert \ge \mathrm{mean}(\lvert W_{hh}\rvert)`$) for edge density and undirected mean shortest path length, and (ii) a **density-matched quantile threshold** (top 25% strongest edges, $`q = 0.75`$) for asymmetric versus mutual dyads and feedforward ($`i \to j \to k, i \to k`$) versus cyclic ($`i \to j \to k \to i`$) 3-node motifs. Complexity trends were fitted by choosing the best-fitting monotonic curve (linear, sigmoid, exponential-asymptote, or hyperbola) by adjusted $`R^2`$.

#### Observations

Relative to random initialization, trained weight matrices display **letter-columnar structure** in $`W_{xh}`$ and **locally clumped blocks** in $`W_{hh}`$ (**Supplementary Figure S3A**). Across all 50 lexicons, signed weight densities shift in opposite directions across the two pathways (**Supplementary Figure S3B**): larger minimal DFAs are associated with broader $`W_{xh}`$ distributions and narrower $`W_{hh}`$ distributions concentrated around zero.

![Clustered weight matrices and signed weight distributions across DFA size](paper/figures/main/fig_weight_matrices_labeled.jpg)

**Supplementary Figure S3.** Input ($`W_{xh}`$) and recurrent ($`W_{hh}`$) weight matrices and signed weight densities across minimal DFA size ($`H = 100`$, seed 1). **A:** Hierarchically clustered $`W_{xh}`$ (top) and $`W_{hh}`$ (bottom) at random initialization versus trained lexicons of DFA sizes 8 (3 words), 9 (2 words), and 13 (5 words). **B:** Signed weight density curves across all 50 mixed vocabularies colored by DFA size.

Across 12 quantitative synaptic and directed-graph metrics plotted against minimal DFA size (**Supplementary Figure S4**):

- **Synaptic norms and input–recurrent ratio (Supplementary Figure S4A)**: Input norm $`\lVert W_{xh}\rVert_F`$ ($`R^2 = 0.91`$, ≈ 10 → 27) and readout norm $`\lVert W_{\text{out}}\rVert_F`$ ($`R^2 = 0.91`$, ≈ 3 → 9) rise with DFA size, whereas recurrent norm $`\lVert W_{hh}\rVert_F`$ drops from small automata (≈ 18–23) to a plateau near ≈ 8 above DFA ≈ 15 ($`R^2 = 0.77`$), producing a steep rise in $`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$ (≈ 0.4 → 3.3, $`R^2 = 0.95`$).
- **Input drive, input-tuning breadth, and global graph sparsity (Supplementary Figure S4B)**: Mean per-unit input-drive fraction rises from ≈ 0.55 to ≈ 0.89 ($`R^2 = 0.94`$), while $`W_{xh}`$ top-1 letter mass declines from ≈ 0.54 to ≈ 0.12 ($`R^2 = 0.96`$). Global edge density declines (≈ 0.43 → 0.39, $`R^2 = 0.76`$) alongside undirected mean shortest path length (≈ 1.575 → 1.545, $`R^2 = 0.66`$).
- **Recurrent dyad and triad motifs (Supplementary Figure S4C)**: Controlling for edge density ($`q = 0.75`$), recurrent connectivity shows higher proportions of asymmetric dyads (≈ 0.845 → 0.90, $`R^2 = 0.66`$) and feedforward triples (≈ 0.08 → 0.14, $`R^2 = 0.78`$) alongside lower mutual dyads (≈ 0.155 → 0.10, $`R^2 = 0.66`$) and 3-node directed cycles (≈ 0.066 → 0.041, $`R^2 = 0.81`$), offering an exploratory link to non-random cortical microcircuit motifs (Song et al., 2005; Perin, Berger, & Markram, 2011; Brunel, 2016; Reimann et al., 2017) subject to multi-seed and dropout controls.

![Quantitative scaling of weight norms, graph structure, dyad motifs, and triad motifs vs minimal DFA size](paper/figures/main/fig_weight_motifs_3x4.jpg)

**Supplementary Figure S4.** Exploratory scaling of synaptic norms, input drive, and recurrent digraph structure with minimal DFA size (50 mixed vocabularies, $`H = 100`$, seed 1; point color = number of words; black curves = best-fitting monotonic trends with $`R^2`$ inset).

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
