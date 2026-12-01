# A Recurrent Network Theory of Statistical Learning: Neural Multiplexing and Automaton-Complexity Scaling

> Working manuscript draft ([PDF](paper/draft.pdf) Â· [LaTeX](paper/draft.tex) Â· [Markdown](paper/draft.md) Â· [HTML](paper/draft.html)) Â· ELSC Annual Retreat 2026 Poster: [PDF](poster/poster.pdf) Â· [HTML](poster/index.html)

**Toviah Moldwin, Raneem Mahajne, and Idan Segev**  
Edmond and Lily Safra Center for Brain Sciences, The Hebrew University of Jerusalem

---

## Highlights

- Minimal finite-state automata offer a predictive framework for statistical learning.
- Next-character RNNs organize dominant geometry around minimal DFA states.
- Multiple lexical features coexist above a DFA-state oracle across neural subspaces.
- Words unfold as invariant cyclic trajectories anchored to a shared boundary hub.
- Larger DFAs expand dimensionality via unit decorrelation and orthogonal packing.

---

## Abstract

When we listen to speech, words run together without pauses, yet infants and adults quickly learn where words begin and end—a process called statistical learning. Classic theories split into two camps: *transitional-probability models* mark boundaries wherever the next sound becomes hard to predict, whereas *chunking and Bayesian lexicon models* explicitly extract and store whole words. Here, we propose a biologically grounded recurrent-network theory of statistical learning. When a simple recurrent neural network (RNN) learns solely to predict the next character in an unsegmented stream, its main internal map organizes around the language’s **minimal deterministic finite automaton (minimal DFA)**—grouping partial words that share identical legal endings—while layering multiple other word features across broader dimensions of neural activity. We test this framework in vanilla RNNs trained on a seven-word overlapping vocabulary ($`H = 50`$, six seeds) and 50 mixed-length English vocabularies ($`H = 100`$, minimal DFA sizes 4–49). Online prediction produces valid word generation and boundary-locked drops in certainty, while population activity clusters tightly by minimal DFA state (within-state cosine ≈ 0.67–0.85) and words trace recurring loops anchored to a shared boundary hub. Benchmarking linear decoders against a **DFA-state oracle** shows that current character, start-aligned position, and word identity coexist above the oracle in progressively wider subspaces alongside widespread mixed selectivity. Finally, learning time scales with minimal DFA size ($`R^2 = 0.92`$), as networks store larger vocabularies by decorrelating units, using more dimensions, and packing states into nearly perpendicular subspaces—mirroring orthogonalized state machines in hippocampus.

**Keywords:** Statistical learning; Word segmentation; Predictive processing; Deterministic finite automata; Recurrent neural networks; Representational geometry

---

## 1. Introduction

### 1.1 What do learners actually store during statistical learning?

Spoken language arrives as a continuous stream of sound, with few reliable pauses between words. Yet 8-month-old infants, adults, and even non-human animals rapidly pick up word-like patterns from just a few minutes of listening, with no feedback or instruction (Saffran, Aslin, & Newport, 1996; Aslin, Saffran, & Newport, 1998; Toro & Trobalón, 2005; Batterink, Paller, & Reber, 2019). In the classic experiment of Saffran et al. (1996), listeners hear a seamless string of nonsense words (such as `bupadokutabakutababupado...`) and afterward easily tell real *words* (`bupado`) apart from *part-words* that straddle a boundary (`padoku`). Despite decades of behavioral and brain research, a basic question remains open: **What kind of internal representation does a learner actually build when picking up words from an unsegmented stream?**

### 1.2 Two existing accounts: Local transitions and stored word chunks

Computational theories of statistical word segmentation have mostly followed two paths (for a review, see Thiessen, Kronstein, & Hufnagle, 2013):

1. **Local transitional-probability (TP) models** propose that learners track how likely one sound is to follow the previous one—forward $`P(x_t \mid x_{t-1})`$ or backward $`P(x_{t-1} \mid x_t)`$—and place word boundaries wherever predictability drops (Saffran et al., 1996; Aslin et al., 1998; Pelucchi, Hay, & Saffran, 2009). This works cleanly for simple artificial languages where words never overlap and all have the same length. Real vocabularies, however, are messy: words vary in length, share prefixes and suffixes, and even sit inside longer words (like *hat* inside *hate*, or *ate* inside *late*, *plate*, and *slate*). In those languages, looking only at adjacent pairs is often ambiguous, and simply marking boundaries does not explain how a learner remembers enough context to generate whole words.
2. **Explicit chunking and Bayesian lexicon models**—such as PARSER (Perruchet & Vinter, 1998), TRACX (French, Addyman, & Mareschal, 2011), and Bayesian word-segmentation models (Goldwater, Griffiths, & Johnson, 2009; Frank, Goldwater, Griffiths, & Tenenbaum, 2010)—handle variable-length, overlapping words by explicitly pulling out and storing discrete *word entries* in a mental dictionary. These models capture a wide range of human behavior, and they build discrete **word-identity slots** directly into the model. Because of that design, they naturally suggest that brain activity should be organized mainly around which word is being heard and how far in from the start of the word we are, and that learning difficulty should scale with the number or length of words.

### 1.3 A recurrent predictive-automaton theory of statistical learning

Here, we explore a third, biologically grounded possibility: that statistical learning arises naturally when a recurrent neural circuit simply tries to predict what comes next in a continuous stream, without built-in boundary detectors or explicit word slots. This idea rests on two foundations:

- **How real neural circuits compute over time**: Circuits in cortex and hippocampus are densely connected recurrent networks whose ongoing activity keeps track of recent sensory history through evolving population patterns (Buonomano & Maass, 2009; Sussillo & Barak, 2013; Mante et al., 2013; Barak, 2017; Vyas et al., 2020)—fitting naturally with **predictive processing** theories of the brain (Rao & Ballard, 1999; Friston, 2005; Clark, 2013). Strikingly, recent in vivo calcium imaging in mouse hippocampus showed that as animals learn structured sequences, neural populations decorrelate and self-organize into an **orthogonalized state machine**—a biological finite-state machine whose internal states point in nearly perpendicular directions in population space (Sun et al., 2025).
- **The minimal state needed for optimal prediction**: Computer science and information theory tell us the smallest possible internal memory needed to predict the next symbol in a stream (Marr, 1982; Crutchfield & Young, 1989; Littman, Sutton, & Singh, 2001). For any finite vocabulary $`\mathcal{V}`$ run together without spaces, optimal prediction requires tracking the current state of the vocabulary’s **minimal deterministic finite automaton (minimal DFA)**. In plain terms, a minimal DFA groups together any two partial words that have the *exact same* legal endings (formally, **Myhill–Nerode equivalence classes**). For instance, in a vocabulary containing *gate*, *late*, and *plate*, once you have heard `ga`, `la`, or `pla`, the exact same continuation (`t` → `e` → word end) comes next—so a predictor can merge all three into one internal state, even though they belong to different words and sit at different distances from word start. Classic work showed that simple recurrent networks (SRNs) trained on next-symbol prediction learn finite-state machines (Cleeremans, Servan-Schreiber, & McClelland, 1989) and show spikes in prediction error at word boundaries (Elman, 1990). Bringing this finite-state lens directly to statistical word segmentation lets us ask how minimal DFA states shape a network’s main neural map, what other word features ride along in the same population, and how neural dimensionality scales as vocabularies grow more complex.

**Figure 1A** gives a concrete example of why minimal DFA size differs from simply counting words. Vocabulary A (`bat`, `bake`, `bank`) and Vocabulary B (`hat`, `hate`, `late`) are perfectly matched on word count ($`N = 3`$), word lengths (one 3-letter and two 4-letter words), and total letters (11). Yet Vocabulary A shares a single prefix branch (`ba-`) whose endings all funnel into one word-completion state, giving a minimal DFA of **6 states**. In Vocabulary B, `hat` is both a complete word and the start of `hate`, while `late` merges with `hate` only at the final `-e`, requiring **8 states** and two distinct completion nodes. If you only count words or word lengths, both vocabularies look identical. Under a **predictive-automaton view**, minimal DFA state count ($`\lvert\mathcal{Q}_{\min}\rvert`$) captures the true predictive complexity of the vocabulary, and neural representations should organize prospectively around what comes next.

![Minimal DFAs of matched vocabularies, Elman RNN and BPTT training setup, and unsupervised acquisition on the seven-word lexicon](paper/figures/demo/fig01_dfa_rnn_learning_c3.jpg)

**Figure 1.** Theoretical framework, model architecture, and unsupervised word acquisition. **A:** Two mixed-length vocabularies matched for word count ($`N = 3`$) and word lengths (3, 4, and 4) yield different minimal deterministic finite automata (minimal DFAs). Vocabulary A (`bat`, `bake`, `bank`; left) collapses into 6 predictive states with one word-completion (accept) node, whereas Vocabulary B (`hat`, `hate`, `late`; right) needs 8 states and two completion nodes because `hat` is nested inside `hate` and merges with `late` only after `-t`. Colors in the sample streams show word identity for visualization; no boundaries are given during training. **B:** Single-layer Elman RNN architecture (top) and sliding-window truncated BPTT training setup (bottom), trained solely by next-character cross-entropy loss with no spaces or word labels. **C:** Training and validation cross-entropy per character (blue, green; left axis) alongside out-of-vocabulary error (dashed orange) and total-variation distance from the uniform training word distribution ($`\mathrm{TV}(P_{\text{gen}}, U)`$, dotted indigo; right axis) during free generation on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1; top), with sample text generated before training (red = invalid) versus after training (green = valid vocabulary words across all three endings; bottom).

Following Marr’s (1982) three levels of analysis, we examine this theory at three scales:
- **Computational level**: Optimal next-symbol prediction over an unsegmented stream defines minimal DFA states as the sufficient internal memory (**Figure 1A**).
- **Algorithmic / representational level**: Analyzing vanilla RNNs trained solely on next-character prediction reveals how minimal DFA states anchor a richer, multi-layered population code—yielding testable predictions about cross-word merging, counting down to the end of a word versus counting up from the start, single-unit mixed selectivity and linear decoding relative to a **DFA-state oracle**, word loops, and how networks expand into more dimensions as vocabularies grow.
- **Implementational level (exploratory)**: Supplementary analyses examine how learned input and recurrent connection weights and circuit motifs change with minimal DFA size (**Supplementary Section S2**).

---

## 2. Computational Framework and Methods

### 2.1 Unsegmented streams, minimal DFAs, and five word-level labels

Each training stream was created by stringing together randomly chosen words from a finite vocabulary $`\mathcal{V}`$, with no spaces or punctuation between words. To compute the vocabulary’s exact **minimal DFA** $`\mathcal{M}_{\min}(\mathcal{V})`$ (with state set $`\mathcal{Q}_{\min}`$), we first built its prefix tree, looped every completed word back to the start of the next word, and merged any states that share identical legal future continuations (Hopcroft minimization).

At every character step $`t`$ in a test stream, we tracked five ground-truth labels so we could test which ones the network’s internal activity reflects:
1. **Minimal DFA state** ($`s_t \in \mathcal{Q}_{\min}`$): which predictive equivalence state the stream is in after seeing $`x_{1:t}`$.
2. **Current character** ($`c_t \in \Sigma`$): the letter just presented at step $`t`$.
3. **Word identity** ($`w_t \in \mathcal{V}`$): which word is currently being processed.
4. **Position from beginning** ($`p_t^{\rightarrow} \in \{0, \dots, \lvert w_t\rvert - 1\}`$): how many letters in from the start of the word (0 = first letter).
5. **Position from end** ($`p_t^{\leftarrow} = \lvert w_t\rvert - 1 - p_t^{\rightarrow}`$): how many letters remain until the end of the word (0 = last letter, counting up toward word start).

### 2.2 Experimental vocabularies

We studied two main vocabulary sets, plus three small vocabularies for visualizing word trajectories:
- **Diagnostic seven-word lexicon** (`seven_word_c3_demo_ns`): $`\mathcal{V} = \{`$`ate`, `cat`, `hat`, `plate`, `plum`, `slate`, `slum`$`\}`$ (lengths 3–5; $`\lvert\Sigma\rvert = 10`$ letters; $`\lvert\mathcal{Q}_{\min}\rvert = 9`$ minimal DFA states, 8 of which recur along the continuous stream with zero singleton states; 23 unique partial words; 60,000-character train / 6,000-character validation stream). Combining three word endings (`-at`, `-ate`, `-um`) with shared prefixes that branch into different suffixes (`pl` → `plate`/`plum`, `sl` → `slate`/`slum`) and different prefixes that merge into shared suffixes across word lengths (`a`/`pla`/`sla` → `t` → `e`, `plu`/`slu` → `m`, `ca`/`ha` → `t`) pulls all five features cleanly apart while keeping the prefix space compact.
- **Small mixed trajectory lexicons** (**Figure 4**): 3-word (`bat`, `pan`, `jar`; DFA = 8), 4-word (`bet`, `sake`, `gleam`, `cement`; DFA = 15), and 6-word (`ban`, `hate`, `mine`, `steam`, `faster`, `talent`; DFA = 23) vocabularies trained from two random initializations.
- **50 mixed-length English vocabularies** (`mixed_vocab_dfa_ns`): To see how learning and representations scale across varied vocabularies, we built a balanced pool of 80 English words (20 words each of lengths 3, 4, 5, and 6). For each vocabulary size $`n \in \{1, \dots, 25\}`$, we drew two vocabularies at random without replacement, giving 50 vocabularies with minimal DFA sizes from 4 to 49 (stream length ≥ 30,000 characters, scaled with vocabulary size). Because these vocabularies were drawn randomly from the full pool, word count and alphabet size naturally grow alongside minimal DFA size; we note this covariance when interpreting scaling trends below.

### 2.3 Recurrent neural network architecture and training

To test what emerges from online prediction alone—without built-in word buffers or attention lookup—we trained simple single-layer Elman RNNs (**Figure 1B**):

```math
\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h), \qquad \hat{\mathbf{p}}_{t+1} = \mathrm{softmax}(W_{\text{out}}\mathbf{h}_t + \mathbf{b}_y)
```

Here $`\mathbf{x}_t \in \{0,1\}^{\lvert\Sigma\rvert}`$ is a one-hot vector for the current letter, $`\mathbf{h}_t \in (-1,1)^H`$ is the network’s internal hidden activity ($`H = 50`$ hidden units for the seven-word demo across six random seeds $`\{1, 2, 3, 5, 7, 8\}`$; $`H = 100`$ for the 50 mixed vocabularies, seed 1), and $`W_{xh}`$, $`W_{hh}`$, and $`W_{\text{out}}`$ are the input, recurrent, and output weight matrices.

Networks were trained with truncated backpropagation through time (BPTT) to minimize next-character cross-entropy loss, using mild $`L_2`$ weight decay ($`\lambda = 10^{-4}`$) and hidden-unit dropout ($`p = 0.10`$ on the seven-word demo, window length 20; $`p = 0.25`$ on the 50 mixed vocabularies, adaptive window length ≥ 8, learning rate 0.04–0.10). Every 20–50 training steps, we logged validation cross-entropy and **out-of-vocabulary word error**—letting the network generate text on its own one letter at a time and measuring the fraction of characters that cannot be parsed into valid words from $`\mathcal{V}^*`$ (equivalently, **word accuracy** $`= 1 - \text{word error}`$). Training stopped early once word error stayed ≤ 3% for consecutive checks (or plateaued).

To verify that low word error does not come from mode-collapsing onto a small subset of easy words, we also measured how closely the empirical distribution of valid words produced during free generation ($`P_{\text{gen}}`$) matches the uniform training distribution ($`U(w) = 1/\lvert\mathcal{V}\rvert`$) using **total-variation (TV) distance**:

```math
\mathrm{TV}(P_{\text{gen}}, U) = \frac{1}{2}\sum_{w \in \mathcal{V}} \bigl\lvert P_{\text{gen}}(w) - \tfrac{1}{\lvert\mathcal{V}\rvert}\bigr\rvert \in [0, 1]
```

where $`\mathrm{TV} = 0`$ indicates exact uniform coverage of all vocabulary words and larger values indicate uneven or collapsed word frequencies (we set $`\mathrm{TV} = 1`$ when a rollout produces no valid words). In **Figure 1C**, we plot $`\mathrm{TV}(P_{\text{gen}}, U)`$ (in %) alongside cross-entropy and out-of-vocabulary error so all error metrics decrease together during training.

### 2.4 Measuring internal geometry, single-unit tuning, and linear readouts

#### Averaging by partial word and measuring population geometry

To inspect what a trained network represents, we fed it held-out streams and recorded its hidden activity $`\mathbf{h}_t`$. To wash out leftover context from whichever word came right before, we also computed *prefix-condensed* activity by averaging $`\mathbf{h}_t`$ across all occurrences of each unique partial word (prefix). We visualized this activity with hierarchical clustering, prefix-by-prefix correlation matrices, and principal component analysis (PCA). To quantify how tightly different features cluster, we measured pairwise cosine similarity within versus between categories (compared against shuffled-label controls) on both the seven-word demo (6 seeds) and the 50 mixed vocabularies. We also tracked how many PCA dimensions the network uses while generating text on its own (closed-loop PC variance spectra), plotted individual word loops, and summarized how synchronized units are in activity rasters using the mean absolute correlation between unit time courses ($`\langle\lvert r\rvert\rangle`$).

#### Peak-vs-rest Selectivity Index (SI)

To see whether individual units act like dedicated detectors for a single category, we shifted each unit’s category-mean responses $`\mu_{i,c}`$ to start at zero ($`r_{i,c} = \mu_{i,c} - \min_{c'}\mu_{i,c'}`$). Nearly silent units (total range $`\max_c \mu_{i,c} - \min_c \mu_{i,c} < 0.25`$) were assigned $`\mathrm{SI} = 0`$; otherwise,

```math
\mathrm{SI}_i(f) = \frac{r_{\max} - \bar{r}_{\text{rest}}}{r_{\max} + \bar{r}_{\text{rest}}}
```

where $`r_{\max}`$ is the unit’s peak category response and $`\bar{r}_{\text{rest}}`$ is its average response across all other categories. Values near 1 indicate sharp tuning to a single category; values near 0 indicate broad responses across categories.

#### Linear decoding and the DFA-state oracle

To test which word features can be read out linearly from the population, we trained linear classifiers on the top $`k`$ principal components, on random subsets of $`k`$ hidden units (30 random draws per seed), or on the full hidden layer ($`k = H`$). Because different features have different numbers of categories $`K`$, we rescaled held-out accuracy relative to uniform chance $`p_0 = 1/K`$ so that 0 equals chance and 1 equals perfect decoding:

```math
\mathrm{Acc}_{\text{cc}} = \frac{\mathrm{Acc} - p_0}{1 - p_0}
```

To see when each feature emerges during learning (**Figure 6B**), we ran the same decoders on checkpoints spanning early training (normalized progress 0.00–0.21).

A crucial subtlety is that even if a network *only* stored the minimal DFA state, a decoder could still guess other features above chance—simply because some DFA states only occur in certain letters or positions. To tell genuine extra encoding apart from this statistical spillover, we defined the **DFA-state oracle**: the highest accuracy any decoder could get if it knew *only* the current minimal DFA state $`s`$ and picked the most likely label $`y`$ for that state:

```math
\mathrm{Acc}_{\text{oracle}}(y) = \sum_{s \in \mathcal{Q}_{\min}} P(s)\,\max_{y} P(y \mid s)
```

placed on the same chance-corrected scale. Because both the linear decoders and the oracle share the exact same linear rescaling relative to $`p_0 = 1/K`$, whether a decoder beats the oracle is unaffected by uneven category frequencies (such as word positions in mixed-length vocabularies, which shift both curves and oracles upward together). Estimating $`\hat{P}(s)`$ and $`\hat{P}(y \mid s)`$ directly on each finite evaluation slice gives a mild upward bias relative to an infinite stream (for example, ≈ 0.25 chance-corrected for word identity on the seven-word lexicon), making $`\mathrm{Acc}_{\text{oracle}}(y)`$ a conservative bar: beating it shows that $`\mathbf{h}_t`$ genuinely carries information about $`y`$ beyond the minimal DFA state alone. Methods for exploratory analyses of connection weights and circuit motifs are given in **Supplementary Section S2**.

---

## 3. Results

### 3.1 Next-character prediction learns valid words, boundary dips, and minimal-DFA activity patterns

We first checked whether simply predicting the next letter is enough to learn the seven-word diagnostic vocabulary (`ate, cat, hat, plate, plum, slate, slum`) from a continuous, unspaced stream (**Figure 1C**). Training and validation cross-entropy fell quickly from random starting values (~2.4 nats/char) to a floor near ~0.55 nats/char—reflecting the unavoidable branching uncertainty at word boundaries (where any of the seven words could start next) and at shared prefixes (`pl`, `sl` → `a` or `u`). Over training, out-of-vocabulary error during free generation dropped from ~98% to ≤ 3% (2.6% on seed 1), while total-variation distance from the uniform training word distribution ($`\mathrm{TV}(P_{\text{gen}}, U)`$) fell in parallel from ~95% to ~14% (**Figure 1C**, dotted indigo). Before training, letting the network generate text produced gibberish; after training, it generated fluent strings of valid words across all three lengths and all three endings (`-at`, `-ate`, `-um`) without collapsing onto a subset of easy words.

Aligning the hidden population’s activity directly above the network’s next-letter predictions $`P(x_{t+1} \mid x_{1:t})`$ alongside the vocabulary’s exact minimal DFA (**Figure 2A**) shows how internal representations map straight onto online prediction (**Figure 2**). Over a continuous stream (**Figure 2B**; `plum plate cat hat ate slum slate`), hidden units fire in clean, repeating patterns that lock directly to upcoming letter predictions: inside deterministic stems, the network is nearly certain of the next letter (`p/s` → `l`, `c/h` → `a`, `ca/ha/a/pla/sla` → `t`, `at/plat/slat` → `e`, `plu/slu` → `m`); at the shared branching prefix `pl`/`sl`, probability splits cleanly 50/50 between `a` (`plate`/`slate`) and `u` (`plum`/`slum`); and the moment any word finishes—across 3-letter (`ate`, `cat`, `hat`), 4-letter (`plum`, `slum`), and 5-letter (`plate`, `slate`) words—predicted probability spreads across all valid word-starting letters (`a`, `c`, `h`, `p`, `s`).

When we average each unit’s activity by partial word across all 23 unique prefixes, biclustered activity aligned with averaged predictions (**Figure 2C**) and the pairwise prefix correlation matrix (**Figure 2D**) make the minimal-DFA organization unmistakable. In **Figure 2C**, every hidden-state cluster sits directly above a matching predictive block: `{p, s}` predict `l`; `{c, h}` predict `a`; `{pl, sl}` split probability evenly between `a` and `u`; `{pla, sla}`, `a`, and `{ca, ha}` predict `t`; `{plu, slu}` predict `m`; `{at, plat, slat}` predict `e`; and all seven completed words (`ate, plate, slate, cat, hat, plum, slum`) cluster side-by-side directly above the shared word-boundary probability band. In **Figure 2D**, partial words sharing the same minimal DFA state form crisp positive correlation blocks—including `{pl, sl}` before they diverge into `-ate` versus `-um`, `{plu, slu}`, `{at, plat, slat}`, and the shared 7-word accept hub (with subtle sub-structure separating `-ate`, `-at`, and `-um` endings). Boundary drops in transitional probability thus emerge directly as the output of minimal-DFA word-completion (accept) states.

![Minimal DFA, aligned sequential and prefix-condensed hidden activations and predictions, and prefix correlation matrix on the seven-word lexicon](paper/figures/demo/fig02_dfa_act_prob_corr_c3_v2.jpg)

**Figure 2.** Minimal DFA structure, aligned hidden-unit activity and next-character predictions, and prefix correlation geometry on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1). **A:** Minimal DFA (9 states, zero singletons), showing both prefix branching (`pl`/`sl` → `-ate` vs. `-um`) and cross-length suffix merging (`a`/`pla`/`sla` → `t` → `e`, `plu`/`slu` → `m`, `ca`/`ha` → `t`) into a shared 7-word accept hub. **B:** Sequential stream excerpt (`plum plate cat hat ate slum slate`): hierarchically clustered hidden-unit activations ($`\tanh`$, top) aligned column-for-column above next-character probability distributions $`P(x_{t+1} \mid x_{1:t})`$ (bottom; red dots = actual next letter; tick color = minimal DFA state). **C:** Prefix-condensed activity averaged across all 23 unique partial words, biclustered across units and prefixes (top), aligned directly above the matching prefix-condensed next-character predictions in the same clustered column order (bottom). **D:** Pairwise Pearson correlation matrix of averaged hidden states across the 23 unique partial words (same clustered order), showing crisp blocks aligned with minimal DFA states across words, lengths, and endings.

---

### 3.2 The network’s dominant map groups partial words by minimal DFA state

Projecting these 23 averaged prefix states onto their top two principal components (capturing 45.5% of total variance: PC1 24.8%, PC2 20.7%) shows the same minimal-DFA layout in 2D (**Figure 3A**). Partial words fall into tight islands matching minimal DFA states (`{p, s}`, `{c, h}`, `{pl, sl}`, `{ca, ha}`, `{pla, sla}`, `{plu, slu}`, `{at, plat, slat}`, and the 7-word accept hub `{cat, hat, ate, plate, slate, plum, slum}` on the right). Coloring those exact same points by the other four features reveals a clear forward-looking hierarchy: **current character** and **position-from-end** line up neatly with the clusters, **position-from-beginning** mixes within cross-length DFA states (`a` vs. `pla`/`sla`, `at` vs. `plat`/`slat`, and completed words of lengths 3–5), and **word identity** is scattered across all of them.

Measuring pairwise cosine similarity on the same trained network (seed 1, $`n = 23`$ unique prefixes) confirms this ranking (**Figure 3B**, left). States sharing the same **minimal DFA state** align most tightly (within-category cosine = 0.67 vs. between-category = 0.06 and label-shuffled control = 0.14), ahead of **current character** (0.54 vs. 0.10), **position-from-beginning** (0.54 vs. 0.05), and **position-from-end** (0.47 vs. 0.05). By contrast, **word identity** falls *below* both between-category and shuffled controls (within = −0.06 vs. between = 0.17, shuffle = 0.14), because prefixes from the same word occupy different DFA states while prefixes from different words share DFA states. Across six independent training seeds, the same separation holds on every run (mean within − between cosine = +0.51 for DFA state vs. −0.19 for word identity). In short, the dominant map inside the RNN is organized around what comes next—and how many letters remain until the word ends.

### 3.3 Other word features ride along in broader dimensions above the DFA-state oracle

Even though minimal DFA states dominate the network’s top two dimensions, that does not mean other word features are gone. Because neuroscientists often look at both individual neurons and linear decoders across full populations, we next asked what single units tune to—and what linear decoders can pull out of wider sets of dimensions.

Looking at peak-vs-rest selectivity (SI) turns up individual units tuned to every single feature (**Supplementary Figure S1**): a DFA-state unit (`h46`, SI = 0.72), a letter unit (`h17`, SI = 0.78), a start-aligned position unit (`h22`, SI = 0.77), a **countdown / word-end** unit (`h8`, SI = 0.75, peaking on the final letters of words across all three endings), and a unit whose average activity peaks on `plum` and `slum` (`h27`, SI = 0.73). Looking closely at `h27`’s time course shows why single-unit averages can be misleading: `h27` dips sharply to −1 specifically on `a` and `t`, which automatically raises its word-averaged activity on `-um` words (`plum`, `slum`) that lack those letters. Single-unit tuning alone therefore mixes together overlapping regularities, which is why we need a population baseline—the **DFA-state oracle**—to test what the network truly encodes beyond minimal DFA state.

Comparing linear decoders against the **DFA-state oracle** across top-$`k`$ principal components and random subsets of $`k`$ hidden units on the same network (seed 1; **Figure 3B**, center and right) uncovers a **multiplexed, layered code**:

1. **Different features live in different numbers of dimensions**: Linear decoding of minimal DFA state and position-from-beginning maxes out within just 3–5 PCs (or ~8–10 random units), and current character reaches ~1.00 within ~10–15 PCs. Unminimized **prefix (trie state)**—the exact partial word seen so far without suffix or boundary merging—climbs across intermediate dimensions to `0.90` at full $`H = 50`$ (`+0.50` above its `0.40` DFA-state oracle). By contrast, word identity stays near chance across the first five PCs, climbing steadily across higher dimensions (PCs 6–20+) to ≈ 0.65 when using all 50 hidden units (mean = 0.60 ± 0.05 across 6 seeds).
2. **Multiple features coexist above the DFA-state oracle**: At the same time, the population clearly carries more than just minimal DFA state. Position-from-end flatlines right on its non-trivial DFA-state oracle ceiling (0.85 vs. oracle 0.86), whereas current character (1.00 vs. oracle 0.75), position-from-beginning (1.00 vs. oracle 0.73), **prefix (trie state)** (0.90 vs. oracle 0.40), and word identity (0.65 vs. oracle 0.25) all beat their DFA-state oracles cleanly once enough dimensions are included. Two complementary mechanisms likely sustain these extra-DFA signals: recurrent activity fades gradually rather than resetting cleanly after every letter (preserving a decaying trace of word-onset identity through shared suffixes), and calibrating balanced, near-uniform generation probabilities across overlapping variable-length words (**Figure 1C**) may further encourage retaining subtle word-specific context in higher-dimensional subspaces so no subset of words dominates. Thus, minimal DFA state anchors the main low-dimensional backbone while letter identity, position from word start, exact prefix, and word identity remain linearly readable across progressively broader subspaces.

![Annotated and feature-colored PCA geometry, feature separation, and multiplexed linear decoding](paper/figures/demo/fig03_pca_and_decoding_c3_v2.jpg)

**Figure 3.** Low-dimensional population geometry, feature separation, and multiplexed linear readouts relative to the DFA-state oracle on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1). **A:** PCA of all 23 averaged prefix states (PC1: 24.8%, PC2: 20.7%) shown first with individual prefix callout fliers (top left) and then colored by minimal DFA state, current character, word identity, position-from-beginning, and position-from-end. **B:** Pairwise within-category, between-category, and label-shuffled cosine similarity (left; $`n = 23`$ prefixes), alongside chance-corrected linear decoding from top-$`k`$ PCs (center) and random subsets of $`k`$ hidden units (right; mean ± s.d. across 15 random draws; broken axis to `★` = full $`H = 50`$ state; dashed horizontals = DFA-state oracle for each feature), including **prefix (trie state)** (indigo). Minimal DFA state aligns tightest while word identity falls below shuffled controls in the dominant geometry; position-from-end flatlines right on its 0.86 DFA-state oracle ceiling, whereas character, position-from-beginning, prefix, and word identity all exceed their oracles across progressively broader subspaces. (Exemplar single-unit traces appear in **Supplementary Figure S1**.)

---

### 3.4 Words trace recurring loops anchored to a shared word-boundary hub

Having seen how static partial words cluster in state space, we next asked how whole words unfold over time during free generation. For three mixed-length vocabularies spanning minimal DFA sizes 8, 15, and 23 across two independent random seeds (**Figure 4A–B**), we pair each seed’s averaged prefix states—with translucent individual-repeat clouds behind every prefix mean and every unique prefix labeled via non-overlapping callout fliers—directly above its unlabeled 160-step closed-loop rollout colored by position from word start in the exact same PCA plane. Inside the trained network, each word is a **highly reproducible directed loop** that leaves from and returns to a shared **word-boundary hub** (dark teal dots in each seed’s top row). Mini bar insets inside each trajectory panel compare time-normalized trajectory cosine similarity in full 100-dimensional state space across all closed-loop word occurrences: repeated occurrences of the *same* word trace nearly identical paths (`within-word cosine = 0.97–1.00`), far higher than trajectories of *different* words (`between-word cosine = 0.14–0.16` for DFA = 15 and `0.34–0.35` for DFA = 23; even in the 3-word fixed-length `bat/pan/jar` vocabulary where all words share a 3-step triangle, within-word cosine stays `1.00` vs. `0.58–0.92` between words). Comparing **Seed 1 (Figure 4A)** and **Seed 2 (Figure 4B)** shows that while the PCA axes rotate or flip across random initializations, the underlying web of loops, branches, hub returns, and within- vs. between-word trajectory separation stays conserved.

![Seed-paired averaged prefix states and closed-loop trajectories with trajectory-similarity insets across DFA 8, 15, and 23](paper/figures/demo/fig04_seed_paired_4x3_insets_v3.jpg)

**Figure 4.** Words as reproducible recurring loops in neural state space across three mixed-length vocabularies: 3 words (`bat`, `pan`, `jar`; DFA = 8, 9 prefixes), 4 words (`bet`, `sake`, `gleam`, `cement`; DFA = 15, 18 prefixes), and 6 words (`ban`, `hate`, `mine`, `steam`, `faster`, `talent`; DFA = 23, 28 prefixes), shown for two independent random seeds (**A:** Seed 1; **B:** Seed 2). Within each seed, the top row shows averaged hidden states for every unique prefix (large dots) overlaid on translucent individual-repeat clouds (small dots) with non-overlapping callout fliers (dot/border color = position from word start; dark teal = completed word / accept hub), and the bottom row shows the same model’s unlabeled 160-step closed-loop rollout in the exact same PCA plane (in-word arrows colored by position from word start; dotted grey = word-end returns). Insets in each closed-loop panel compare pairwise time-normalized trajectory cosine similarity in full $`H = 100`$ state space (mean ± s.d.) across repeated occurrences of the *same* word (`same`, blue; `0.97–1.00`) versus *different* words (`diff`, grey; `0.14–0.35` on mixed-length vocabularies).

---

### 3.5 Learning speed, neural dimensionality, and readouts scale with minimal DFA size across 50 vocabularies

To make sure these findings are not an artifact of one handcrafted vocabulary, we trained larger RNNs ($`H = 100`$, seed 1) on **50 mixed-length English vocabularies** (random draws of 1–25 words of lengths 3–6) spanning minimal DFA sizes from 4 to 49.

Across all 50 vocabularies, learning speed, population dimensionality, state geometry, and single-unit tuning all track minimal DFA size closely (**Figure 5**):
- **Learning speed (Figure 5A–C)**: The number of training steps needed to reach ≤ 3% word error rises smoothly with minimal DFA count (**Figure 5A**; $`\log_{10}\text{iterations}`$ vs. DFA states: $`R^2 = 0.92`$, growing from ~300 steps for tiny DFAs to ~25,000 steps for DFA ≈ 45–49), and both validation cross-entropy (**Figure 5B**) and word-error learning curves (**Figure 5C**) separate cleanly by minimal DFA size.
- **Expanding into more dimensions by decorrelating units (Figure 5D–E)**: Beyond predicting learning time, **Figure 5** shows *how* the network makes room for larger vocabularies. As minimal DFA size grows, the closed-loop PCA variance curves flatten out (**Figure 5D**): small-DFA networks pack 40–55% of their activity variance into PC1 and live in 3–5 dimensions, whereas large-DFA networks spread activity across 15–20+ dimensions. Representative 100-step activity rasters (**Figure 5E**) show what this looks like across individual units: at low complexity, units move together in broad synchronous bands (DFA = 4, $`\langle\lvert r\rvert\rangle = 0.38`$), whereas at high complexity they break apart into denser, more independent time courses (DFA = 49, $`\langle\lvert r\rvert\rangle = 0.19`$). Storing a bigger state machine pushes units to decorrelate and recruit more dimensions.
- **Packing states into perpendicular directions while single-unit tuning flips (Figure 5F–G)**: Looking at cosine similarity across the 50 vocabularies reveals the geometric payoff of this expansion. At the population level (**Figure 5F**, left–right), states sharing the same **minimal DFA state** remain the most tightly aligned (within-label cosine ≈ 0.70–0.85 across DFA 7–49; **Figure 5F**, left), ahead of current character (≈ 0.41) and word position (≈ 0.28–0.40), while **word identity** sits near or below zero (≈ −0.20 to 0.00). Meanwhile, cosine similarity *between* different states climbs from negative values (≈ −0.38, where a few states simply point in opposite directions) toward zero (≈ 0.05; **Figure 5F**, center) as more states pack into $`\mathbb{R}^{100}`$. Together with the flatter PCA spectra and lower unit correlations (**Figure 5D–E**), this drift toward zero between-state cosine shows that the network fits more states by arranging them into roughly perpendicular (orthogonal) population directions—closely echoing the orthogonalized state-machine geometry recently seen in hippocampal CA1 (Sun et al., 2025). Taking the **within − between cosine difference** ($`\Delta\cos`$; **Figure 5F**, right) summarizes this population hierarchy cleanly after learning: minimal DFA state maintains the largest separation ($`\Delta\cos \approx +0.93 \to +0.67`$), ahead of current character and word position ($`\approx +0.25`$ to $`+0.40`$), while word identity stays negative ($`\approx -0.23 \to -0.10`$). At the single-unit level (**Figure 5G**; mean ± s.e.m. across units for DFA ≥ 10, excluding the 5 tiny 1–3-word vocabularies where features collapse 1-to-1), however, the ranking flips upside down: **minimal DFA state has the lowest single-unit selectivity (≈ 0.34–0.37)**—below character (≈ 0.36–0.38), word identity, and position (≈ 0.44). Because DFA states are encoded combinatorially across many units, no single unit needs to fire for just one state; meanwhile, average single-unit word selectivity drops steadily as vocabularies grow (≈ 0.47 → 0.33).

Because these 50 vocabularies were drawn randomly from the 80-word bank, word count and alphabet size co-vary with minimal DFA size. These results therefore show that minimal DFA count is a clean summary axis across mixed vocabularies, while isolating its independent causal effect from word count and alphabet size remains an important follow-up (Section 4.4).

![Scaling of acquisition curves, dimensionality, activation rasters, cosine geometry, and unit selectivity across 50 mixed vocabularies](paper/figures/compare/fig_mixed_scaling_and_geom_v8.jpg)

**Figure 5.** Learning speed, dimensionality expansion via unit decorrelation, near-orthogonal state packing, and single-unit selectivity across 50 mixed-length English vocabularies ($`H = 100`$, seed 1). **A:** $`\log_{10}`$ training steps to reach ≤ 3% word error versus minimal DFA size ($`R^2 = 0.92`$). **B:** Validation cross-entropy learning curves colored by DFA size. **C:** Word-error learning curves (dashed line = 3% criterion). **D:** Closed-loop PC variance spectra colored by DFA size. **E:** Representative 100-step hidden-unit activity rasters (units hierarchically clustered per panel) from DFA = 4 to DFA = 49, showing progressive unit decorrelation ($`\langle\lvert r\rvert\rangle`$: 0.38 → 0.19). **F:** Population cosine geometry of prefix-averaged hidden states across all five lexical features: within-label cosine (left), between-label cosine shifting from opposite-pointing toward near-orthogonal packing (center), and within − between cosine separation ($`\Delta\cos`$) after learning (right). **G:** Per-run single-unit selectivity (mean ± s.e.m. across units; $`\text{DFA} \ge 10`$, $`n = 45`$ vocabularies, excluding the 5 tiny 1–3-word vocabularies where features collapse 1-to-1), showing the lowest single-unit selectivity for DFA alongside a steady downward trend in single-unit word selectivity.

Splitting the 50 vocabularies into low-to-mid complexity (DFA 4–29, $`n = 25`$) and high complexity (DFA 29–49, $`n = 25`$) and plotting both raw chance-corrected PCA decoding (top row) and each vocabulary’s **paired excess over its own DFA-state oracle** ($`\mathrm{Acc}_{\text{cc}} - \mathrm{Acc}_{\text{oracle}}`$, bottom row; mean ± s.e.m.; **Figure 6A**) removes between-vocabulary baseline variance and reveals the exact same multiplexed hierarchy seen in the seven-word demo (**Figure 3B**). In both groups, **minimal DFA state** is the fastest-rising readout (reaching ~1.00 raw accuracy and its 0.0 oracle ceiling within ~5 PCs), and **position-from-end** climbs right up to 0.0 without ever exceeding its DFA-state oracle even when using all 100 PCs (`★`, confirming it is inherited as a causal byproduct of predictive state). By contrast, **current character** and **position-from-beginning** cross cleanly above 0.0 within ~4–6 PCs (reaching ≈ +0.16 to +0.23 above their oracles), while **prefix (trie state)** (indigo) and **word identity** (vermilion) start below their oracles in the first 5 PCs before crossing 0.0 around ~8–12 PCs and rising to the **largest oracle excesses**—with full-state prefix readout reaching **0.99 raw (`+0.26` to `+0.36` above its DFA-state oracle)** and word identity reaching `0.83–0.90` raw (`+0.32` to `+0.40` above oracle).

Following these raw and paired oracle-excess readouts across **all 100 PCs** over early training (normalized progress 0.00–0.21, while free-generation word accuracy climbs from ~0.00 to ~0.79–0.90; **Figure 6B**) reveals how rapidly multiplexed representations emerge alongside behavioral learning. In the raw view (top row), DFA state, current character, and position-from-beginning climb rapidly toward ceiling while word identity rises steadily (~0.05 → 0.77–0.87) in tandem with rising word accuracy (dotted black). In the paired oracle-excess view (bottom row), **current character**, **position-from-beginning**, and **word identity** all cross cleanly above 0.0 (with word identity reaching ≈ +0.29 to +0.33 above its DFA-state oracle by progress = 0.21), while minimal DFA state reaches 0.0 and position-from-end stays at or below 0.0 throughout.

Evaluating the same cross-validated linear word decoder separately by **letters remaining until word end** (`5 → 0 (end)`) across all 46 vocabularies with at least three words (**Figure 6C**) reveals *where inside a word* this extra-DFA word identity lives and how closely it tracks the causal information ceiling. Across within-word countdown position (**Figure 6C**, first two panels), we benchmark three linear readouts against two position-dependent oracles: the **DFA-state oracle** (best accuracy given only the current minimal DFA state, which collapses to `0.035` at `0 (end)` as all words merge into the accept hub) and the **prefix oracle** (best accuracy given the exact partial word seen so far—the true causal ceiling, climbing to `1.00` at word end). Strikingly, full hidden-state word readout tracks right up against the **prefix oracle** across the entire word (`0.64 → 0.97` raw at `0 (end)` vs. prefix oracle `1.00`), whereas readout from the dominant DFA subspace (top 5 PCs) remains near chance and drops to `0.065`, and an intermediate **top-10 PC** readout sits cleanly in between (`≈ 0.59` at 1 letter remaining, dropping to `0.31` at word end). Subtracting each vocabulary’s own position-specific DFA-state oracle before averaging (**Figure 6C**, second panel) confirms that full-state readout hugs the paired prefix-oracle ceiling (`+0.93` vs. `+0.965` at `0 (end)`) while top-10 PCs reach `+0.27` and top-5 PCs stay at or below `0.0`. Focusing specifically on this word-completion (`0 (end)`) readout across all 46 vocabularies (**Figure 6C**, third panel) reveals a sharp dimensional scaling signature: full hidden-state readout remains near ceiling (`≈ 0.90–1.00`) across the entire minimal DFA range (8–49), whereas **top-10 PC** readout starts near `1.00` on small automata and **drops steeply to `≈ 0.00` by DFA ≈ 45–49** (with top-5 PCs falling from `≈ 0.23` to `0.00`)—showing directly how larger state machines push whole-word identity out into higher-dimensional subspaces. Finally, tracking word-completion readout over training across all 48 multi-word vocabularies (**Figure 6D**, colored by minimal DFA size) shows that larger vocabularies start closer to chance (`≈ 0.07–0.38` for DFA ≥ 28) and climb smoothly toward ceiling as recurrent weights learn the automaton.

![Symmetric raw and paired oracle-excess linear readouts across PCs and early learning, plus word-identity readout by countdown position, DFA size, and training](paper/figures/compare/fig_mixed_decoding_raw_and_paired_v12.jpg)

**Figure 6.** Population linear readouts across the 50 mixed-length English vocabularies ($`H = 100`$). **A (top-left 2×2):** Final PCA decoding versus top-$`k`$ PCs (broken axis to `★` = all 100 PCs / full hidden state) split by minimal DFA size (DFA 4–29 vs. DFA 29–49), including **prefix (trie state)** (indigo) evaluated on the same 50 checkpoints, shown as raw chance-corrected accuracy (top) and paired excess over each vocabulary’s own DFA-state oracle ($`\mathrm{Acc}_{\text{cc}} - \mathrm{Acc}_{\text{oracle}}`$, bottom; dashed `0.0` = oracle; mean ± s.e.m.). **B (top-right 2×2):** Early learning dynamics using all 100 PCs over normalized training progress (0.00–0.21), alongside free-generation word accuracy ($`1 - \text{word error}`$, dotted black; right axis). **C (bottom left–center, 3 panels):** Word-identity readout analysis across vocabularies ($`n = 46`$ with $`\ge 3`$ words): raw chance-corrected word readout (left) and paired excess over each vocabulary’s position-specific DFA-state oracle (center) as a function of letters remaining until word end (`5` down to `0 (end)`), comparing full 100-unit hidden state (vermilion circles), top 10 PCs (emerald diamonds), and top 5 PCs (blue squares) against both the **prefix oracle** (black dash-dot causal ceiling) and the position-dependent **DFA-state oracle** (dashed grey), alongside final word-end (`0 (end)`) readout versus minimal DFA size across all 46 vocabularies (right). **D (bottom right):** Word-end (`0 (end)`) linear readout over training iterations across all 48 multi-word vocabularies, colored by minimal DFA size (viridis colorbar).

Exploratory analyses of how learned input ($`W_{xh}`$) and recurrent ($`W_{hh}`$) weight matrices, connection strengths, and small circuit motifs scale with minimal DFA size across these 50 vocabularies are reported in **Supplementary Section S2** (**Supplementary Figures S2–S3**).

---

## 4. General Discussion

### 4.1 How predictive states relate to transitional-probability and chunking theories

Theories of statistical learning have long been framed as a debate between **tracking local transitions** (Saffran et al., 1996; Aslin et al., 1998) and **storing explicit word chunks or Bayesian dictionaries** (Perruchet & Vinter, 1998; Goldwater et al., 2009; Frank et al., 2010; French et al., 2011). The **predictive-automaton framework** offers a third perspective grounded directly in online prediction: the states of the vocabulary’s **minimal deterministic finite automaton (minimal DFA)** form the main low-dimensional backbone of a richer, multiplexed population code.

This view naturally brings together observations from both classic camps while making fresh predictions of its own. Sharp drops in transitional probability at word boundaries (**Figure 2**) fall straight out of minimal-DFA word-completion states, without needing any separate boundary detector. At the same time, the network generates valid variable-length, overlapping words (**Figure 1C**) and keeps multiple kinds of word information layered across its population: minimal DFA states and countdown to word end organize its dominant low-dimensional map (**Figures 2–3A**), words trace recurring loops anchored to a shared word-boundary hub (**Figure 4**), and current character, position from word start, and word identity all remain linearly readable above the DFA-state oracle in broader dimensions (**Figures 3B, 6**), emerging at different speeds during learning. One predictive recurrent circuit can thus handle online anticipation while still letting downstream areas read out richer lexical and positional details.

### 4.2 Biological recurrence, orthogonalized state machines, and classic sequence theory

A core reason to model statistical learning with recurrent neural networks is biological: circuits in cortex and hippocampus are densely recurrent systems that keep track of time by steering population activity along ongoing trajectories (Buonomano & Maass, 2009; Sussillo & Barak, 2013; Mante et al., 2013; Barak, 2017; Vyas et al., 2020). Our results line up closely with recent in vivo recordings from mouse hippocampus showing that learning structured sequences drives neural populations to decorrelate and self-organize into an **orthogonalized state machine**—a biological finite-state automaton whose internal states occupy nearly perpendicular directions in population space (Sun et al., 2025).

In our next-character RNNs, growing the vocabulary’s minimal DFA triggers a strikingly similar geometric shift: individual units decorrelate ($`\langle\lvert r\rvert\rangle`$: 0.38 → 0.19), population activity spreads across more principal components (**Figure 5D–E**), and cosine similarity between distinct states moves toward zero (**Figure 5F**, center). This dimensionality expansion via unit decorrelation is a key mechanistic finding in its own right, showing how a continuous recurrent circuit packs a larger state machine without letting distinct contexts interfere. At the single-neuron level, however, an intriguing difference stands out. Whereas hippocampal CA1 in Sun et al. (2025) developed sparse, dedicated “state cells” well captured by Hebbian and clone-structured models, our dense $`\tanh`$ RNNs trained with error-driven learning achieve near-orthogonality at the population level through **distributed mixed selectivity** (so single units actually show their lowest peak selectivity for DFA even as DFA dominates population geometry; **Figure 5F–G**). Whether biological brains split this labor—favoring sparse state cells in hippocampus and distributed mixed-selectivity state machines in neocortex—and how Hebbian versus error-driven learning rules shape that trade-off are open questions worth testing directly.

More broadly, our work builds on two classic connectionist pillars—**Cleeremans, Servan-Schreiber, and McClelland (1989)**, who showed that simple recurrent networks trained to predict the next symbol internalize finite-state automata, and **Elman (1990)**, who showed that next-character prediction errors spike at word boundaries—as well as formal predictive-state theory ($`\varepsilon`$-machines and predictive state representations; Crutchfield & Young, 1989; Littman et al., 2001) and recent studies of automaton and belief-state geometry in Transformers (Liu et al., 2023; Shai et al., 2024).

Cleeremans et al. (1989) demonstrated finite-state learning in simple recurrent networks years before the infant statistical-learning paradigm of Saffran et al. (1996) and outside the debate between transitional probabilities and word chunking. Bringing that finite-state lens directly to unsupervised word segmentation turns it into a concrete, testable theory of statistical learning. Building on that foundation, our study (1) compares minimal-DFA geometry directly against competing word-level codes (word identity, position from start, countdown from end, and current character) in overlapping variable-length vocabularies, showing that minimal DFA anchors the dominant low-dimensional map while other word features coexist in broader subspaces; (2) introduces the **DFA-state oracle** to separate information inherited for free from predictive state from information genuinely layered on top of it, revealing distinct subspace dimensionalities, learning speeds, and an inverted population-versus-single-unit selectivity ranking; and (3) maps complexity scaling across **50 mixed-length English vocabularies** ($`H = 100`$, DFA sizes 4–49), uncovering dimensionality expansion via unit decorrelation and near-orthogonal state packing (with exploratory weight and circuit-motif analyses in **Supplementary Section S2**).

### 4.3 Four testable predictions for behavior and brain recordings

Treating the trained RNN as a minimal computational model yields four concrete predictions for human behavioral and neural experiments:

1. **Minimal DFA size should predict learning difficulty**: Artificial-language studies usually vary the number of words, word length, or local transitional probabilities. Our theory predicts that when word count and word lengths are perfectly matched—as in Vocabulary A (`bat, bake, bank`, DFA = 6) versus Vocabulary B (`hat, hate, late`, DFA = 8; **Figure 1A**)—**minimal DFA state count** should predict how hard a language is for humans to learn and segment better than word count or word length alone.
2. **Cross-word merging, unit decorrelation, and higher dimensionality in brain activity**: In MEG, ECoG, fMRI, or large-scale neural recordings during exposure to overlapping variable-length artificial languages (spoken analogues of our `-ate`/`-at` vocabulary), representational similarity analysis (RSA) should find stronger clustering by **predictive state** and **countdown to word end** than by word identity or position from word start—consistent with growing evidence for predictive sequence codes in human auditory cortex and hippocampus (Schapiro et al., 2013, 2017; Batterink & Paller, 2017; Henin et al., 2021; Heilbron et al., 2022; Gwilliams et al., 2022). Furthermore, exposing learners to vocabularies with larger versus smaller minimal DFAs should produce measurable **population decorrelation, higher neural dimensionality, and more orthogonal state geometry** (**Figure 5**), extending the hippocampal state-machine findings of Sun et al. (2025) to unsupervised word segmentation.
3. **Different features should emerge at different speeds and dimensionalities**: Early in exposure, decoding of predictive state, countdown position, current sound, and start position should rise quickly alongside behavioral learning in low-dimensional subspaces, whereas word-identity decoding should appear more slowly and live mainly in higher-order, lower-variance dimensions above the predictive-state oracle (**Figure 6B**).
4. **Using the Predictive-State Oracle as a neural benchmark**: Single units in a predictive RNN can look clearly tuned to word starts, countdown positions, or specific words (**Supplementary Figure S1**), and average single-unit selectivity actually ranks DFA lowest even though DFA dominates population geometry (**Figure 5F–G**). Comparing linear decoding against a **predictive-state (DFA) oracle** gives neuroscientists a practical control: it cleanly separates features genuinely multiplexed beyond optimal prediction (like current sound, start position, and high-dimensional word identity in **Figures 3B and 6**) from features inherited automatically as statistical byproducts of prediction (like countdown to word end, which sits right on its DFA oracle).

### 4.4 Limitations and next steps

Several simplifications bound what we can conclude here and point to clear follow-up studies. First, our streams use clean, discrete one-hot letters with equally frequent words, leaving out acoustic noise, coarticulation, prosody, and realistic word-frequency skew; moving to noisy continuous inputs and probabilistic grammars naturally extends minimal DFAs to continuous belief-state ($`\varepsilon`$-machine) manifolds. Second, our goal here was to map representational geometry, multiplexed decoding, and dimensionality scaling in next-character RNNs; testing these models head-to-head against PARSER, TRACX, and Bayesian segmentation models on classic human behavioral benchmarks (e.g., Saffran et al., 1996; Aslin et al., 1998; Frank et al., 2010) is an essential next step. Third, single-layer vanilla RNNs trained with backpropagation omit biological constraints like Dale’s law (separate excitatory and inhibitory neurons) and local plasticity rules; testing E/I-constrained RNNs and other sequence architectures (such as Transformers) will clarify which predictions come generally from next-token prediction and which depend specifically on recurrence. Fourth, in our 50-vocabulary sweep, word count and alphabet size grow alongside minimal DFA size; controlled comparisons that hold alphabet size and word count fixed (along with multi-seed and dropout controls for the exploratory weight analyses in **Supplementary Section S2**) will be needed to pin down each factor’s independent causal role.

Taken together, viewing statistical learning through minimal predictive states links one simple unsupervised goal—predicting what comes next—to boundary-locked drops in certainty, a multiplexed neural code anchored by minimal DFA geometry, and dimensionality expansion through unit decorrelation and near-orthogonal state packing, offering a concrete set of predictions for both behavioral and brain experiments.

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

### S1. Exemplar single-unit selectivity

![Exemplar selective hidden units with category means and overall single-unit selectivity distribution](paper/figures/demo/fig_example_units_c3_v3.jpg)

**Supplementary Figure S1.** Single-unit selectivity on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$). **A:** Top exemplar hidden units for each lexical feature on a shared stream excerpt (`plum plate cat hat ate slum slate`; seed 1): category-colored lollipop activation traces (left) paired with full-stream category means ± s.d. (right). Individual units exhibit clear tuning for minimal DFA state (`h46`), current character (`h17`), start-aligned position (`h22`), word-end countdown (`h8`), and word-averaged activity (`h27`, whose negative selectivity for `a` and `t` elevates its mean response on `plum` and `slum`). **B:** Overall single-unit peak-vs-rest selectivity index (SI) distributions pooled across all six random seeds (300 units total; dashed vertical lines = feature means).

---

### S2. Exploratory synaptic weight and recurrent digraph-motif analyses

#### Methods

To explore how learned connectivity co-varies with lexical complexity across the 50 mixed vocabularies ($`H = 100`$, seed 1, dropout $`p = 0.25`$), we measured Frobenius norms ($`\lVert W_{xh}\rVert_F`$, $`\lVert W_{hh}\rVert_F`$, $`\lVert W_{\text{out}}\rVert_F`$), the input-to-recurrent ratio ($`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$), per-unit mean input-drive fraction,

```math
\text{input-drive fraction}_i = \frac{\overline{\lvert W_{xh}\rvert}_i}{\overline{\lvert W_{xh}\rvert}_i + \overline{\lvert W_{hh}\rvert}_i}
```

averaged across hidden units $`i`$, and $`W_{xh}`$ **top-1 letter mass** (the mean across units of $`\max_j \lvert W_{xh,ij}\rvert / \sum_{j'} \lvert W_{xh,ij'}\rvert`$). Recurrent digraph metrics were computed on off-diagonal $`\lvert W_{hh}\rvert`$ under two thresholds: (i) a **mean threshold** ($`\lvert W_{hh,ij}\rvert \ge \mathrm{mean}(\lvert W_{hh}\rvert)`$) for edge density and undirected mean shortest path length, and (ii) a **density-matched quantile threshold** (top 25% strongest edges, $`q = 0.75`$) for asymmetric versus mutual dyads and feedforward ($`i \to j \to k, i \to k`$) versus cyclic ($`i \to j \to k \to i`$) 3-node motifs. Complexity trends were fitted by choosing the best-fitting monotonic curve (linear, sigmoid, exponential-asymptote, or hyperbola) by adjusted $`R^2`$.

#### Observations

Relative to random initialization, trained weight matrices display **letter-columnar structure** in $`W_{xh}`$ and **locally clumped blocks** in $`W_{hh}`$ (**Supplementary Figure S2A**), most visible in small-DFA networks (e.g., DFA = 8, 9) and finer-grained at larger DFA sizes (DFA = 13 and above). Across all 50 lexicons, signed weight densities shift in opposite directions across the two pathways (**Supplementary Figure S2B**): larger minimal DFAs are associated with broader $`W_{xh}`$ distributions and narrower $`W_{hh}`$ distributions concentrated around zero.

![Clustered weight matrices and signed weight distributions across DFA size](paper/figures/main/fig_weight_matrices_labeled.jpg)

**Supplementary Figure S2.** Input ($`W_{xh}`$) and recurrent ($`W_{hh}`$) weight matrices and signed weight densities across minimal DFA size ($`H = 100`$, seed 1). **A:** Hierarchically clustered $`W_{xh}`$ (top) and $`W_{hh}`$ (bottom) at random initialization versus trained lexicons of DFA sizes 8 (3 words), 9 (2 words), and 13 (5 words) on a shared signed-symmetric log color scale. **B:** Signed weight density curves across all 50 mixed vocabularies colored by DFA size; larger DFAs show broader $`W_{xh}`$ densities and sharper $`W_{hh}`$ densities around zero.

Across 12 quantitative synaptic and directed-graph metrics plotted against minimal DFA size (**Supplementary Figure S3**):

- **Synaptic norms and input–recurrent ratio (Supplementary Figure S3A)**: Input norm $`\lVert W_{xh}\rVert_F`$ ($`R^2 = 0.91`$, ≈ 10 → 27) and readout norm $`\lVert W_{\text{out}}\rVert_F`$ ($`R^2 = 0.91`$, ≈ 3 → 9) rise with DFA size, whereas recurrent norm $`\lVert W_{hh}\rVert_F`$ drops from small automata (≈ 18–23) to a plateau near ≈ 8 above DFA ≈ 15 ($`R^2 = 0.77`$), producing a steep rise in the **input-to-recurrent ratio** $`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$ (≈ 0.4 → 3.3, $`R^2 = 0.95`$).
- **Input drive, input-tuning breadth, and global graph sparsity (Supplementary Figure S3B)**: Mean per-unit **input-drive fraction** rises from ≈ 0.55 to ≈ 0.89 ($`R^2 = 0.94`$), while $`W_{xh}`$ **top-1 letter mass** declines from ≈ 0.54 to ≈ 0.12 ($`R^2 = 0.96`$), indicating a shift from narrow single-character input weights toward broader mixed-character input profiles. On the mean-thresholded strong-$`\lvert W_{hh}\rvert`$ digraph, global **edge density declines** (≈ 0.43 → 0.39, $`R^2 = 0.76`$) alongside a modest reduction in undirected **mean shortest path length** (≈ 1.575 → 1.545, $`R^2 = 0.66`$).
- **Recurrent dyad and triad motifs (Supplementary Figure S3C)**: Controlling for edge density ($`q = 0.75`$ threshold), recurrent connectivity shows higher proportions of **asymmetric (unidirectional) dyads** (≈ 0.845 → 0.90, $`R^2 = 0.66`$) alongside lower proportions of **mutual (reciprocal) dyads** (≈ 0.155 → 0.10, $`R^2 = 0.66`$), while **feedforward triples** ($`i \to j \to k, i \to k`$) rise from ≈ 0.08 to ≈ 0.14 ($`R^2 = 0.78`$) and **3-node directed cycles** ($`i \to j \to k \to i`$) decline from ≈ 0.066 to ≈ 0.041 ($`R^2 = 0.81`$).

If these trends generalize to biologically constrained circuits, they offer an exploratory functional link between environmental sequential complexity and non-random microcircuit motif enrichment reported in mammalian cortical connectomes (Song et al., 2005; Perin, Berger, & Markram, 2011; Brunel, 2016; Reimann et al., 2017). Because this sweep evaluates a single random seed under fixed hidden-state dropout ($`p = 0.25`$) and co-varying alphabet size, multi-seed replication and dropout/regularization ablations will be required to separate complexity-driven remodeling from regularization or alphabet effects.

![Quantitative scaling of weight norms, graph structure, dyad motifs, and triad motifs vs minimal DFA size](paper/figures/main/fig_weight_motifs_3x4.jpg)

**Supplementary Figure S3.** Exploratory scaling of synaptic norms, input drive, and recurrent digraph structure with minimal DFA size (50 mixed vocabularies, $`H = 100`$, seed 1; point color = number of words; black curves = best-fitting monotonic trends with $`R^2`$ inset). **A (Synaptic norms):** $`\lVert W_{xh}\rVert_F`$, $`\lVert W_{hh}\rVert_F`$, $`\lVert W_{\text{out}}\rVert_F`$, and $`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$. **B (Input drive & recurrent graph structure):** per-unit mean input-drive fraction, $`W_{xh}`$ top-1 letter mass, mean-thresholded digraph density, and mean shortest path length. **C (Recurrent dyad & triad motifs, $`q = 0.75`$):** asymmetric dyad, mutual dyad, feedforward triple, and 3-node cycle rates. Larger minimal DFAs co-occur with stronger distributed input drive and higher rates of asymmetric dyads and feedforward triples alongside fewer reciprocal cycles.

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
