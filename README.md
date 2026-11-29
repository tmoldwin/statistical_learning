# A Recurrent Network Theory of Statistical Learning: Neural Multiplexing and Automaton-Complexity Scaling

**Toviah Moldwin, Raneem Mahajne, and Idan Segev**  
Edmond and Lily Safra Center for Brain Sciences, The Hebrew University of Jerusalem

Working manuscript draft ([paper/draft.md](paper/draft.md)) · ELSC Annual Retreat 2026 Poster: [PDF](poster/poster.pdf) · [HTML](poster/index.html)

---

## Highlights

- Minimal finite-state automata offer a predictive framework for statistical learning.
- Next-character RNNs organize dominant geometry around minimal DFA states.
- Multiple lexical features coexist above a DFA-state oracle across neural subspaces.
- Larger DFAs expand dimensionality via unit decorrelation and orthogonal packing.
- Larger minimal DFAs co-occur with feedforward weight-graph motifs in RNNs.

---

## Abstract

A central question in cognitive science is what internal representations learners acquire during statistical learning—the unsupervised extraction of word-like structure from continuous, unsegmented sensory streams. Two major traditions have shaped accounts of this ability: *local transitional-probability accounts*, which identify boundaries at dips in adjacent conditional probabilities, and *explicit chunking or Bayesian lexicon accounts*, which store or infer discrete word tokens as primary representational units. Here, we formulate and evaluate a predictive dynamical alternative spanning computational, representational, and implementational levels: when recurrent neural circuits minimize online next-token prediction error, their dominant population geometry embeds the language’s **minimal deterministic finite automaton (minimal DFA)**—the equivalence classes of input histories sharing identical future continuations—while simultaneously multiplexing multiple lexical and positional variables across neural subspaces.

We analyze vanilla recurrent neural networks (RNNs) trained solely on next-character prediction over unsegmented streams across a diagnostic eight-word lexicon ($`H = 50`$, six seeds) and 50 mixed-length English vocabularies ($`H = 100`$, minimal DFA sizes 4–49). Five findings and testable predictions emerge. First, valid word generation and boundary-locked drops in transitional probability arise directly from next-character prediction. Second, hidden population activity forms a **multiplexed, subspace-stratified representation**: dominant population geometry and top principal components align most strongly with prospective **minimal DFA state** (within-state cosine ≈ 0.70–0.85; eight-word demo $`\eta^2 \approx 0.88`$) and countdown position-from-end, while word identity sits near the shuffle baseline in overall geometry ($`\eta^2 \approx 0.06`$). Third, benchmarking linear decoders against a formal **DFA-state oracle** reveals that the population encodes multiple lexical variables beyond minimal DFA state alone—current character, onset-referenced position, and word identity—accessible across subspaces of increasing dimensionality and distinct learning timescales alongside pervasive single-unit mixed selectivity. Fourth, across the 50 mixed vocabularies, acquisition iterations track minimal DFA state count ($`\log_{10}\text{iterations}`$, $`R^2 = 0.92`$), and the network stores growing state machines by decorrelating unit activity, expanding neural manifold dimensionality, and packing states toward near-orthogonality—paralleling recent in vivo evidence for orthogonalized state machines in mammalian hippocampus. Fifth, in an exploratory single-seed weight analysis, larger minimal DFAs are associated with higher input-to-recurrent weight ratios ($`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$, $`R^2 = 0.95`$) and higher proportions of feedforward triad motifs ($`R^2 = 0.78`$) alongside fewer 3-node cycles ($`R^2 = 0.81`$). Together, these results outline a predictive-automaton framework for statistical learning and generate concrete behavioral, representational, and circuit-level predictions for empirical testing.

**Keywords:** Statistical learning; Word segmentation; Predictive processing; Deterministic finite automata; Recurrent neural networks; Representational geometry

---

## 1. Introduction

### 1.1 The representational question in statistical learning

Spoken language arrives as a continuous acoustic stream without consistent silences or explicit boundary cues between words. Yet 8-month-old infants, adults, and non-human animals rapidly detect word-like regularities from brief, unsupervised exposure to continuous sequences (Saffran, Aslin, & Newport, 1996; Aslin, Saffran, & Newport, 1998; Toro & Trobalón, 2005; Batterink, Paller, & Reber, 2019). In the paradigm of Saffran et al. (1996), listeners exposed to an unsegmented concatenation of trisyllabic pseudowords (e.g., `bupadokutabakutababupado...`) subsequently discriminate recurring *words* (`bupado`) from boundary-spanning *part-words* (`padoku`). Despite extensive behavioral, developmental, and neuroimaging work, an open theoretical question persists: **What primary representational structure does a learner acquire during unsupervised statistical learning?**

### 1.2 Existing accounts: Local transitional probabilities and explicit word chunks

Computational accounts of statistical word segmentation have largely developed along two lines (for review, see Thiessen, Kronstein, & Hufnagle, 2013):

1. **Local transitional-probability (TP) and boundary-detection accounts** propose that learners track adjacent conditional probabilities—forward $`P(x_t \mid x_{t-1})`$ or backward $`P(x_{t-1} \mid x_t)`$—and segment streams where TPs drop locally (Saffran et al., 1996; Aslin et al., 1998; Pelucchi, Hay, & Saffran, 2009). Local TPs account well for non-overlapping, fixed-length artificial languages, yet natural lexicons feature overlapping prefixes and suffixes, variable word lengths, and words nested inside longer words (e.g., *hat* inside *hate*, or *ate* inside *late*, *plate*, and *slate*). In such lexicons, adjacent transition statistics are frequently ambiguous across positions, and boundary-threshold accounts leave unspecified how sequential context is maintained for sequence generation.
2. **Explicit chunking and Bayesian lexicon-extraction accounts**—including memory-based chunkers such as PARSER (Perruchet & Vinter, 1998), autoassociative chunk extractors such as TRACX (French, Addyman, & Mareschal, 2011), and non-parametric Bayesian segmentation models (Goldwater, Griffiths, & Johnson, 2009; Frank, Goldwater, Griffiths, & Tenenbaum, 2010)—address variable-length and overlapping lexicons by explicitly extracting, reinforcing, or inferring discrete *word tokens* in a mental lexicon. These models account for a wide range of human behavioral findings while building discrete **word-identity units** (lexical slots or stored chunks) into their architecture or hypothesis space. Accordingly, they naturally lead to the expectation that internal representations should organize prominently around word identity and start-aligned chunk position, and that acquisition difficulty should track lexicon size (number of words) or word length.

### 1.3 A predictive-automaton theory of statistical learning

Here, we propose a biologically grounded alternative: that statistical learning emerges when a recurrent neural circuit minimizes online next-token prediction error over a continuous sensory stream, without dedicated boundary detectors or explicit word slots. This proposal draws on two converging foundations:

- **Biological recurrence and neural state machines**: Cortical and hippocampal microcircuits are densely recurrent dynamical networks whose ongoing activity integrates sensory history through state-dependent population trajectories (Buonomano & Maass, 2009; Sussillo & Barak, 2013; Mante et al., 2013; Barak, 2017; Vyas et al., 2020), aligning naturally with **predictive processing** (Rao & Ballard, 1999; Friston, 2005; Clark, 2013). Crucially, recent in vivo calcium imaging of mouse hippocampus demonstrated that learning structured sequential tasks causes neural populations to decorrelate and self-organize into an **orthogonalized state machine**—a biological finite-state automaton whose latent states become nearly orthogonal in population space (Sun et al., 2025).
- **Minimal automata as the sufficient statistic for prediction**: Formal language theory and computational mechanics identify the exact computational-level sufficient statistic for online sequence prediction (Marr, 1982; Crutchfield & Young, 1989; Littman, Sutton, & Singh, 2001). For any finite vocabulary $`\mathcal{V}`$ concatenated without separators, optimal next-symbol prediction requires tracking the current state of the vocabulary’s **minimal deterministic finite automaton (minimal DFA)**. Minimal DFA states correspond to **Myhill–Nerode equivalence classes**: any two input prefixes that share the exact same distribution of legal future continuations belong to the same predictive equivalence state, even when they occur inside different words and at different positions from word onset. Classic connectionist work established that simple recurrent networks (SRNs) trained on next-symbol prediction internalize finite-state automaton states (Cleeremans, Servan-Schreiber, & McClelland, 1989) and exhibit elevated prediction errors at word boundaries (Elman, 1990). Applying this finite-state principle directly as a theory of statistical word segmentation allows us to examine both how minimal DFA geometry anchors the dominant population code and how multiple lexical features coexist across neural subspaces, how population dimensionality and unit decorrelation scale with lexical complexity, and what circuit-level weight patterns accompany increasing grammatical complexity.

**Figure 1** illustrates how minimal DFA complexity can diverge from basic lexicon statistics. Vocabulary A (`bat`, `bake`, `bank`) and Vocabulary B (`hat`, `hate`, `late`) are matched on word count ($`N = 3`$), word-length distribution (one 3-letter and two 4-letter words), and total character count (11 characters). Because Vocabulary A shares a single prefix branch (`ba-`) whose completions merge onto one accept state, its minimal DFA has **6 states**. In Vocabulary B, `hat` is both a complete word and a prefix of `hate`, while `late` merges with `hate` only at the final `-e`, yielding **8 states** and two distinct accept nodes. Under an explicit lexicon-count view, both vocabularies contain three equal-length-matched words. Under a **predictive-automaton view**, minimal DFA state count ($`\lvert\mathcal{Q}_{\min}\rvert`$) captures the predictive state complexity of the lexicon, and internal neural representations should align prospectively with predictive equivalence classes.

![Mixed vocabularies matched for word count yield distinct minimal DFAs](paper/figures/demo/fig_mixed_vocab_dfa_examples.jpg)

**Figure 1.** Two mixed-length vocabularies matched for lexicon size ($`N = 3`$ words) and word-length distribution (lengths 3, 4, and 4) yield distinct minimal deterministic finite automata (minimal DFAs). Vocabulary A (`bat`, `bake`, `bank`; left) collapses into 6 predictive equivalence states with a single accept (word-completion) node, whereas Vocabulary B (`hat`, `hate`, `late`; right) requires 8 states and two distinct accept nodes because `hat` is nested inside `hate` and converges with `late` only after `-t`. Colors in the sample streams illustrate word identity for visualization; boundaries are omitted during training.

Framing statistical learning around minimal predictive-equivalence states organizes our investigation across Marr’s (1982) three levels of analysis:
- **Computational level**: Optimal next-symbol prediction over an unsegmented lexicon defines minimal DFA equivalence classes as the sufficient internal state (**Figure 1**).
- **Algorithmic / representational level**: Analyzing vanilla RNNs trained solely on next-character prediction reveals how this automaton anchors a multiplexed continuous representation, yielding testable predictions regarding cross-word prefix merging, prospective (*position-from-end*) versus retrospective (*position-from-beginning*) alignment, single-unit mixed selectivity and linear subspace readouts benchmarked against a **DFA-state oracle**, closed-loop word trajectories, and dimensionality expansion via unit decorrelation across mixed vocabularies (**Table 1**).
- **Implementational level**: Examining learned input and recurrent weight matrices across 50 mixed vocabularies yields exploratory circuit-level hypotheses linking lexical complexity to synaptic norm balance and local directed-graph motifs.

**Table 1.** Competing accounts of statistical learning and their contrasting theoretical expectations.

| Testable Dimension | Local TP / Boundary-Dip Models | Explicit Chunking / Bayesian Lexicon Models | Predictive-Automaton Framework (Present Work) |
| :--- | :--- | :--- | :--- |
| **Primary representational structure** | Adjacent transition statistics (forward/backward TPs) | Discrete stored word chunks / lexical slots | Minimal DFA equivalence states anchoring a multiplexed population code |
| **Cross-word prefix merging** | Merges identical local elements or bigrams | Keeps prefixes segregated by word identity | Merges distinct prefixes across words and lengths whenever future continuations match |
| **Temporal reference frame** | Local / adjacent | Start-anchored (position from word onset) | Prospective / end-anchored (strong alignment with DFA state and position-from-end; weaker position-from-beginning) |
| **Word-identity & multi-feature coding** | Absent | Prominent, low-dimensional, co-emerging with segmentation | Multiplexed across subspaces: minimal DFA anchors top PCs, while character, onset position, and word identity are linearly decodable above the DFA oracle in broader subspaces |
| **Single-unit vs. population code** | Unspecified | Dedicated word/chunk detectors or winner-take-all pools | Distributed combinatorial DFA population code with mixed single-unit selectivity (inverted population vs. single-unit ranking) |
| **Proposed complexity axis** | Alphabet / pairwise transition count | Lexicon size ($`N`$) and/or word length ($`L`$) | Minimal DFA state count ($`\lvert\mathcal{Q}_{\min}\rvert`$), summarizing $`N`$, $`L`$, and lexical overlap |
| **Implementational / circuit hypothesis** | Unspecified | Dedicated lexical memory buffers | Higher $`\lvert\mathcal{Q}_{\min}\rvert`$ associated with distributed input drive, asymmetric dyads, and feedforward triad motifs over cycles |

---

## 2. Computational Framework and Methods

### 2.1 Unsegmented corpora, minimal DFAs, and lexical feature labels

Each corpus was an unsegmented stream formed by concatenating uniformly sampled words from a finite vocabulary $`\mathcal{V}`$ without spaces or boundary delimiters. For each $`\mathcal{V}`$, we built its prefix trie, connected completed word ends back to the onset transitions of $`\mathcal{V}^+`$, and applied Hopcroft minimization to obtain the unique minimal DFA $`\mathcal{M}_{\min}(\mathcal{V})`$ with state set $`\mathcal{Q}_{\min}`$.

At every timestep $`t`$ in an evaluation stream, we assigned five ground-truth categorical labels:
1. **Minimal DFA state** ($`s_t \in \mathcal{Q}_{\min}`$): the exact predictive equivalence class after observing $`x_{1:t}`$.
2. **Current character** ($`c_t \in \Sigma`$): the sensory input at timestep $`t`$.
3. **Word identity** ($`w_t \in \mathcal{V}`$): the lexical item currently being processed.
4. **Position from beginning** ($`p_t^{\rightarrow} \in \{0, \dots, \lvert w_t\rvert - 1\}`$): forward index from word onset (0 = first character).
5. **Position from end** ($`p_t^{\leftarrow} = \lvert w_t\rvert - 1 - p_t^{\rightarrow}`$): prospective countdown to word completion (0 = final character, increasing toward word onset).

### 2.2 Experimental lexicons

We analyzed two primary lexicon regimes alongside a small set of vocabularies for trajectory visualization:
- **Diagnostic eight-word lexicon** (`eight_word_ate_at_demo_ns`): $`\mathcal{V} = \{\text{ate, cat, gate, hat, late, mat, plate, slate}\}`$ (lengths 3–5; $`\lvert\Sigma\rvert = 9`$ characters; $`\lvert\mathcal{Q}_{\min}\rvert = 8`$ minimal DFA states; 27–30 condensed in-word prefixes; 30,000-character corpus, 90% train / 10% validation). Combining a length-varying `-ate` suffix chain (`ate`, `gate`, `late`, `plate`, `slate`) with an overlapping `-at` family (`cat`, `hat`, `mat`) breaks confounds among the five features: distinct prefixes at different onset positions share identical DFA states (e.g., `a` at position 1, `ga`/`la` at position 2, and `pla`/`sla` at position 3 all predict `t` → `e` → boundary), while the two suffix families separate countdown position-from-end (`ca`/`ha`/`ma` vs. `at`/`gat`/`lat`/`plat`/`slat`) from exact continuation identity.
- **Small mixed trajectory lexicons** (**Figure 6**): 2-word (`pet`, `mine`; DFA = 7), 3-word (`bat`, `pan`, `jar`; DFA = 8), and 4-word (`bet`, `sake`, `gleam`, `cement`; DFA = 15) mixed lexicons trained across two random initializations.
- **50 mixed-length English vocabularies** (`mixed_vocab_dfa_ns`): To examine scaling across heterogeneous lexicons without holding word count or word length fixed, we constructed a balanced bank of 80 English words (20 words each of lengths 3, 4, 5, and 6). For each word count $`n \in \{1, \dots, 25\}`$, two vocabularies were sampled without replacement using a fixed random seed, producing 50 lexicons spanning $`\lvert\mathcal{Q}_{\min}\rvert \in [4, 49]`$ (corpus length ≥ 30,000 characters, scaled with lexicon size). Because vocabularies were drawn randomly from the pooled bank, word count and alphabet size co-vary with minimal DFA size in this sweep; we account for this covariance when interpreting scaling trends below.

### 2.3 Recurrent neural network architecture and training

To study online prediction in a minimal recurrent architecture without built-in chunking buffers or explicit attention lookup, we trained single-layer vanilla Elman RNNs (**Figure 2**):

```math
\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h), \qquad \hat{\mathbf{p}}_{t+1} = \mathrm{softmax}(W_{\text{out}}\mathbf{h}_t + \mathbf{b}_y)
```

where $`\mathbf{x}_t \in \{0,1\}^{\lvert\Sigma\rvert}`$ is a one-hot character input, $`\mathbf{h}_t \in (-1,1)^H`$ is the hidden state ($`H = 50`$ for the eight-word demo across six random seeds $`\{1, 2, 3, 5, 7, 8\}`$; $`H = 100`$ for the 50 mixed vocabularies, seed 1), and $`W_{xh}`$, $`W_{hh}`$, and $`W_{\text{out}}`$ are the input, recurrent, and readout weight matrices.

Networks were trained via truncated backpropagation through time (BPTT) minimizing next-character cross-entropy with $`L_2`$ weight decay ($`\lambda = 10^{-4}`$) and hidden-state dropout ($`p = 0.15`$ on the eight-word demo, sequence length 16; $`p = 0.25`$ on the 50 mixed vocabularies, adaptive sequence length ≥ 8, learning rate 0.04–0.10). Every 50 iterations, we recorded validation cross-entropy and **out-of-vocabulary word error**, defined as the fraction of characters in a stochastic autoregressive rollout that cannot be segmented into valid words from $`\mathcal{V}^*`$. Training stopped early once word error stayed ≤ 3% across three consecutive evaluations (or reached plateau).

![Elman RNN architecture and next-character BPTT training](plots/training_diagram/02_bptt_and_rnn.svg)

**Figure 2.** Model architecture and unsupervised training setup. A single-layer Elman RNN receives one-hot character inputs $`\mathbf{x}_t`$ from an unsegmented stream, updates recurrent hidden states $`\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h)`$, and produces a softmax probability distribution over the next character. Weights are updated solely via next-character cross-entropy loss across consecutive stream windows (bottom) using truncated BPTT, with no word-boundary cues or lexical labels.

### 2.4 Representational, selectivity, decoding, and weight-motif analyses

#### Prefix condensation and population geometry

Trained RNNs were teacher-forced over held-out streams to collect hidden states $`\mathbf{h}_t`$. To average out transient cross-word carryover, *prefix-condensed* representations averaged $`\mathbf{h}_t`$ across occurrences of each unique in-word prefix. We computed agglomerative hierarchical clusterings of units and prefixes, pairwise prefix Pearson correlation matrices, PCA embeddings, pairwise within-category / between-category / label-shuffled $`L_2`$ distances and ANOVA variance explained ($`\eta^2`$) on the eight-word demo (6 seeds), and within- and between-label cosine similarity against label-shuffled controls across the 50 mixed vocabularies. Closed-loop PCA variance spectra and open-loop word trajectories were extracted from rollouts of trained models; population coherence in activation rasters was summarized by the mean pairwise absolute correlation across unit time courses ($`\langle\lvert r\rvert\rangle`$).

#### Peak-vs-rest Selectivity Index (SI)

For each unit $`i`$ and categorical feature $`f`$, category-mean activations $`\mu_{i,c}`$ were shifted to nonnegative rates $`r_{i,c} = \mu_{i,c} - \min_{c'}\mu_{i,c'}`$. Flat units (total range $`\max_c \mu_{i,c} - \min_c \mu_{i,c} < 0.25`$) were set to $`\mathrm{SI} = 0`$; otherwise,

```math
\mathrm{SI}_i(f) = \frac{r_{\max} - \bar{r}_{\text{rest}}}{r_{\max} + \bar{r}_{\text{rest}}}
```

where $`r_{\max} = \max_c r_{i,c}`$ and $`\bar{r}_{\text{rest}}`$ is the mean shifted rate over all non-maximal categories.

#### Chance-corrected linear decoding and the DFA-state oracle

Linear classifiers decoded each feature from top-$`k`$ PCs, random subsets of $`k`$ hidden units (30 draws per seed), or full hidden states ($`k = H`$), evaluated on held-out sequences and chance-corrected relative to uniform label chance $`p_0 = 1/K`$:

```math
\mathrm{Acc}_{\text{cc}} = \frac{\mathrm{Acc} - p_0}{1 - p_0}
```

Learning-stage readouts (**Figure 10B**) evaluated the same probes across sparse checkpoints spanning early normalized training progress (0.00–0.21). To separate genuine encoding of a non-DFA feature $`y`$ from statistical carryover of automaton state, we defined the **DFA-state oracle**:

```math
\mathrm{Acc}_{\text{oracle}}(y) = \sum_{s \in \mathcal{Q}_{\min}} P(s)\,\max_{y} P(y \mid s)
```

transformed onto the same chance-corrected scale. Accuracy above $`\mathrm{Acc}_{\text{oracle}}(y)`$ indicates that $`\mathbf{h}_t`$ retains information about $`y`$ beyond minimal DFA state identity alone.

#### Synaptic weights and directed-graph motifs

We measured Frobenius norms ($`\lVert W_{xh}\rVert_F`$, $`\lVert W_{hh}\rVert_F`$, $`\lVert W_{\text{out}}\rVert_F`$), the input-to-recurrent ratio ($`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$), per-unit mean input-drive fraction,

```math
\text{input-drive fraction}_i = \frac{\overline{\lvert W_{xh}\rvert}_i}{\overline{\lvert W_{xh}\rvert}_i + \overline{\lvert W_{hh}\rvert}_i}
```

averaged across hidden units $`i`$, and $`W_{xh}`$ **top-1 letter mass** (the mean across units of $`\max_j \lvert W_{xh,ij}\rvert / \sum_{j'} \lvert W_{xh,ij'}\rvert`$). Recurrent digraph metrics were computed on off-diagonal $`\lvert W_{hh}\rvert`$ under two thresholds: (i) a **mean threshold** ($`\lvert W_{hh,ij}\rvert \ge \mathrm{mean}(\lvert W_{hh}\rvert)`$) for edge density and undirected mean shortest path length, and (ii) a **density-matched quantile threshold** (top 25% strongest edges, $`q = 0.75`$) for asymmetric versus mutual dyads and feedforward ($`i \to j \to k, i \to k`$) versus cyclic ($`i \to j \to k \to i`$) 3-node motifs. Complexity trends were fitted by choosing the best-fitting monotonic curve (linear, sigmoid, exponential-asymptote, or hyperbola) by adjusted $`R^2`$.

---

## 3. Results

### 3.1 Implicit word acquisition and emergent transitional-probability boundaries

We first verified that next-character prediction suffices to learn the diagnostic eight-word `-ate`/`-at` lexicon (`ate, cat, gate, hat, late, mat, plate, slate`) from an unsegmented stream (**Figure 3A**). Training and validation cross-entropy dropped from random initialization (~2.3–3.5 nats/char) to a plateau near ~0.58 nats/char, reflecting the irreducible uncertainty at word boundaries. Over the same ~300–400 iterations, out-of-vocabulary error during autoregressive rollout fell from ~98% to ≤ 3%. Before training, open-loop sampling produced random character strings; after training, the network generated valid concatenations of vocabulary words across all three word lengths.

Inspecting the trained model’s softmax outputs $`P(x_{t+1} \mid x_{1:t})`$ across sequential timesteps and all 27 condensed in-word prefixes shows how transitional-probability boundary signatures emerge from online prediction (**Figure 3B**). Inside words, predicted probability concentrates near unity on the legal continuation (`p` → `l`, `g/h/l/m/pl/sl` → `a`, `a/ga/ha/la/ma/pla/sla` → `t`, `at/gat/lat/plat/slat` → `e`). At word completion—across 3-letter (`ate`, `hat`, `mat`), 4-letter (`gate`, `late`), and 5-letter (`plate`, `slate`) words—probability mass spreads across the valid word-initial characters (`a`, `c`, `g`, `h`, `l`, `m`, `p`, `s`). Drops in transitional probability at word boundaries thus appear directly as output readouts of minimal-DFA accept states.

![Learning curves, before/after text generation, and next-character probability distributions](paper/figures/demo/fig03_04_learning_and_probs.jpg)

**Figure 3.** Unsupervised acquisition and emergent boundary-locked predictive uncertainty on the eight-word `-ate`/`-at` lexicon ($`H = 50`$, seed 1). **A:** Training and validation cross-entropy per character (blue, green) alongside out-of-vocabulary character error during autoregressive rollout (dashed orange; left), and stochastic generation before training (red = out-of-vocabulary) versus after training (green = valid vocabulary words; right). **B:** Next-character probability distributions $`P(x_{t+1} \mid x_{1:t})`$ (red dots = actual next character) over sequential teacher-forced timesteps (top) and averaged over 27 unique in-word prefixes (bottom; tick color = minimal DFA state). Predictions approach certainty inside words and disperse across legal word-onset letters at every accept state across all word lengths.

---

### 3.2 Population geometry aligns with minimal-DFA states and boundary countdown

We next examined how the hidden population represents lexical structure internally on the eight-word lexicon. Across sequential timesteps, hidden units exhibit structured, repeating activation patterns (**Figure 4A**). When hidden states are averaged by in-word prefix and biclustered across units and prefixes (**Figure 4B**), prefixes group predominantly by **minimal DFA state**: `{ga, la, pla, sla}` form one cluster, `{ha, ma}` form a second, `{at, gat, lat, plat, slat}` form a third, and word completions `{hat, mat}` and `{ate, gate, late, plate, slate}` cluster adjacent to one another across 3-, 4-, and 5-letter words.

![Sequential hidden-unit activation heatmap and prefix-clustered activations](paper/figures/demo/fig05_06_activations.jpg)

**Figure 4.** Hidden-unit population activity on the eight-word `-ate`/`-at` lexicon ($`H = 50`$, seed 1). **A:** Hidden-unit activations ($`\tanh`$) across sequential timesteps of an unsegmented corpus excerpt (units hierarchically clustered; $`x`$-axis tick color = minimal DFA state). **B:** Prefix-condensed activations (27 unique prefixes averaged over 50 timesteps), biclustered across hidden units and prefixes. Prefixes sharing identical predictive continuations (minimal DFA state) cluster largely together across words and onset positions.

The prefix-by-prefix Pearson correlation matrix (**Figure 5A**) makes this equivalence-class organization directly visible. Distinct prefixes at different positions from word start show strong positive correlation whenever they belong to the same minimal DFA state—grouping `a`, `ga`, `la`, `pla`, and `sla` into one correlation block; `at`, `gat`, `lat`, `plat`, and `slat` into a second; and completed words (`cat`, `hat`, `ate`, `gate`, `late`, `plate`, `slate`) into a shared accept-state block (with weaker internal sub-structure differentiating `-at` from `-ate` endings).

Projecting condensed hidden states onto their top two principal components (64.5% of variance: PC1 36.1%, PC2 28.4%) illustrates the low-dimensional manifold geometry (**Figure 5B**). In this 2D plane, prefixes separate into compact clusters matching minimal DFA states. Coloring the same projection by the four alternative lexical features reveals a clear prospective hierarchy: **current character** and **position-from-end** align cleanly across clusters, **position-from-beginning** mixes within shared DFA clusters, and **word identity** is interspersed across all clusters.

Pairwise $`L_2`$ distances across six independent seeds confirm this ordering quantitatively (**Figure 5B**, bottom right). Mean within-category distance relative to between-category and label-shuffled baselines is smallest for **minimal DFA state** (≈ 2.3 vs. ≈ 7.6 between/shuffle), followed by **current character** (≈ 3.6) and **position-from-end** (≈ 3.7). **Position-from-beginning** shows substantially weaker clustering (≈ 5.9), and **word identity** sits at the shuffle baseline (within-distance ≈ 7.8 vs. between/shuffle ≈ 7.3–7.4). Complementary variance-explained estimates computed on the same six-seed hidden states agree with these distance profiles ($`\eta^2 \approx 0.88`$ for DFA state, ≈ 0.38 for position-from-beginning, and ≈ 0.06 for word identity). Thus, the dominant hidden geometry of the trained RNN is organized around prospective predictive equivalence and countdown to word completion.

![Hidden-state correlation matrix, PCA geometry by lexical feature, and multi-seed feature separation](paper/figures/demo/fig07_08_corr_and_pca.jpg)

**Figure 5.** Equivalence-class correlation structure, low-dimensional population geometry, and multi-seed feature separation on the eight-word `-ate`/`-at` lexicon. **A:** Pairwise Pearson correlation matrix of condensed hidden states across 28 unique in-word prefixes (hierarchically clustered; tick color = minimal DFA state), showing block-diagonal modules aligned with minimal DFA states across words and lengths. **B:** PCA of condensed hidden states (PC1: 36.1%, PC2: 28.4%) colored by minimal DFA state, current character, word identity, position-from-beginning, and position-from-end, alongside pairwise within-category, between-category, and label-shuffled $`L_2`$ distances (bottom right; mean ± s.d. across 6 seeds). Minimal DFA state shows the tightest clustering, followed by current character and position-from-end, while word identity matches shuffled controls.

---

### 3.3 Words as topologically invariant trajectories anchored to boundary hubs

Having seen that individual prefix states cluster around minimal DFA states, we next asked how complete words unfold dynamically through this state space. Visualizing prefix states together with open-loop word trajectories across small mixed-length vocabularies (2–4 words, minimal DFA sizes 7–15) and two random initializations (**Figure 6**) provides a clear dynamical picture. Within the trained hidden state space, words correspond to **directed cyclic trajectories** radiating from and returning to a shared **word-boundary accept hub**. In the 3-word lexicon (`bat`, `pan`, `jar`; DFA = 8), all three words depart from distinct onset states (`b`, `p`, `j`), pass through aligned medial states (`ba`, `pa`, `ja`), and return to a common accept cluster (`bat`/`pan`/`jar`). In the 4-word variable-length lexicon (`bet`, `sake`, `gleam`, `cement`; DFA = 15), trajectories of lengths 3, 4, 5, and 6 form distinct loops that converge onto the same accept hub. Across independent random initializations (top vs. bottom rows), PCA axes rotate or reflect, while the transition topology of loops, branches, and hub convergence recurs consistently.

![Prefix states and open-loop word trajectories across mixed vocabularies and seeds](paper/figures/demo/fig_word_trajectories.jpg)

**Figure 6.** Words as recurring dynamical loops. Prefix states and open-loop word trajectories projected into PCA space for mixed vocabularies of 2 words (`pet`, `mine`; DFA = 7), 3 words (`bat`, `pan`, `jar`; DFA = 8), and 4 words (`bet`, `sake`, `gleam`, `cement`; DFA = 15) across two independent training seeds (rows). Words trace directed trajectories anchored to a shared accept/boundary hub with conserved transition topology across seeds.

---

### 3.4 Multiplexed lexical representations, single-unit mixed selectivity, and the DFA-state oracle

While low-dimensional geometry and open-loop trajectories reveal the minimal-DFA backbone of the representation, they leave open which additional lexical variables remain linearly decodable across broader subspaces or individual hidden units. Because electrophysiology and cognitive neuroscience frequently examine single-neuron tuning alongside population decoding, we next analyzed single-unit selectivity and multi-dimensional linear readouts on the eight-word lexicon.

Evaluating peak-vs-rest selectivity (SI) uncovers exemplar units tuned to every lexical feature (**Supplementary Figure S1**): a DFA-state unit (`h2`, SI = 0.65), a character-tuned unit (`h12`, SI = 0.80), a **word-onset** unit (`h39`, SI = 0.92, active specifically at position 0), a **position-from-end** unit (`h32`, SI = 0.69), and a unit showing elevated mean activation for `hat` and `mat` (`h6`, SI = 0.68). Examining `h6`’s trace illustrates how single-unit means combine multiple regularities: `h6` drops to −1 specifically on the word-final character `e` of the `-ate` words, raising its mean response on the shorter `-at` words (`hat`, `mat`) that lack a final `e`. Single-unit tuning alone therefore conflates lexical variables that share overlapping contingencies—motivating a population-level baseline to test which features are encoded beyond minimal DFA state.

Benchmarking linear population decoders against the **DFA-state oracle** across top-$`k`$ principal components and random neuron subsets (6 seeds; **Figure 7A–B**) reveals a **multiplexed, subspace-stratified code**:

1. **Subspace stratification across lexical features**: Linear decoding of minimal DFA state, position-from-end, and current character saturates within the first 3–5 PCs (or ~8–10 random neurons). Position-from-beginning reaches ≈ 0.92 within ~6–7 PCs. Word-identity decoding remains near chance (≤ 0.10) across the first five PCs, climbing steadily across higher-order PCs (6–20+) to ≈ 0.57 when reading out the full 50-unit hidden state.
2. **Multiple lexical features coexist beyond the DFA-state oracle**: At the same time, the population retains substantial lexical information beyond minimal DFA state alone. Position-from-end tracks its DFA-state oracle closely (≈ 1.00), whereas current character (≈ 0.98 vs. oracle ≈ 0.76), position-from-beginning (≈ 0.92 vs. oracle ≈ 0.56), and word identity (≈ 0.57 vs. oracle ≈ 0.23) all exceed their respective DFA-state oracles when broader subspaces or the full hidden state are read out. Because recurrent dynamics are continuous and leaky, multiple forms of lexical information coexist within the same population: minimal DFA state anchors the dominant low-dimensional backbone, while character identity, onset-referenced position, and word identity remain linearly accessible across progressively broader subspaces.

Tracking mean single-unit SI over training (**Figure 7C**) shows that selectivity across all features rises rapidly during the initial collapse in word error; thereafter, position, DFA, and character SI remain stable while **word-identity SI peaks early and decreases gradually** (≈ 0.42 → 0.34) as representations compress toward shared predictive states. Across all six seeds, pooled single-unit SI distributions overlap broadly across all five features (**Figure 7D**), indicating pervasive **mixed selectivity** across the hidden population.

![Linear decoding vs PCs and random neurons, SI over training, and SI density](paper/figures/demo/fig10_decoding_2x2.jpg)

**Figure 7.** Multiplexed linear readouts relative to the DFA-state oracle and single-unit selectivity dynamics on the eight-word lexicon (6 seeds). **A–B:** Chance-corrected linear decoding from top-$`k`$ PCs (**A**) and random subsets of $`k`$ hidden units (**B**; mean ± s.d.; ★ = full $`H = 50`$ state; dashed horizontals = DFA-state oracle for each feature). DFA state, position-from-end, and character saturate within 3–5 PCs, while character, position-from-beginning, and word identity all exceed their DFA-state oracles across progressively broader subspaces. **C:** Mean single-unit SI across training (seed 1) alongside word error (dashed grey); word-identity SI peaks early and declines over training. **D:** Pooled single-unit SI densities ($`\mathrm{SI} > 0`$, 6 seeds) showing overlapping mixed selectivity. (Exemplar single-unit traces appear in **Supplementary Figure S1**.)

---

### 3.5 Acquisition speed, neural dimensionality, and readout dynamics track minimal DFA complexity across 50 mixed lexicons

To test whether these representational patterns hold beyond a single handcrafted lexicon, we trained RNNs ($`H = 100`$, seed 1) on **50 mixed-length English vocabularies** (random draws of 1–25 words from balanced length-3/4/5/6 banks) spanning minimal DFA sizes from 4 to 49.

Across this heterogeneous suite, acquisition dynamics and population dimensionality closely track minimal DFA state count (**Figure 8**):
- **Acquisition speed**: Validation cross-entropy and word-error curves stratify cleanly by minimal DFA size (**Figure 8A–B**), and training iterations to reach ≤ 3% word error rise smoothly with minimal DFA state count (**Figure 8C**; $`\log_{10}\text{iterations}`$ vs. DFA states: $`R^2 = 0.92`$, ranging from ~300 iterations at small DFAs to ~25,000 iterations at DFA ≈ 45–49).
- **Manifold dimensionality and population decorrelation**: Beyond showing that acquisition cost scales with minimal DFA size, **Figure 8D–E** reveals a key representational mechanism for how the network stores larger state spaces. Closed-loop PCA variance spectra flatten progressively as DFA size increases (**Figure 8D**): small-DFA models concentrate 40–55% of trajectory variance into PC1 and saturate within 3–5 PCs, whereas larger-DFA models recruit 15–20+ dimensions. Corresponding 100-timestep hidden-state rasters (**Figure 8E**) show how this expansion is implemented at the population level: activity transitions from globally synchronous banded patterns at low complexity (DFA = 4, $`\langle\lvert r\rvert\rangle = 0.37`$) to denser, decorrelated unit dynamics at high complexity (DFA = 49, $`\langle\lvert r\rvert\rangle = 0.21`$). Storing a larger finite-state machine therefore drives the recurrent population to decorrelate individual unit time courses and expand into higher-dimensional subspaces.

Because random draws from the 80-word bank allow word count and alphabet size to co-vary with minimal DFA size, these scaling trends establish minimal DFA count as a parsimonious summary axis across mixed vocabularies; isolating the independent causal contribution of DFA state count from word count and alphabet size remains a target for matched-count and fixed-alphabet controls (Section 4.4).

![Scaling of learning curves, acquisition iterations, PC spectra, and activation rasters with DFA size](paper/figures/compare/fig_mixed_scaling_reorg.jpg)

**Figure 8.** Scaling of learning curves, acquisition iterations, closed-loop dimensionality, and population coherence with minimal DFA size across 50 mixed-length English vocabularies ($`H = 100`$, seed 1). **A–B:** Validation cross-entropy (**A**) and word-error (**B**, dashed line = 3% criterion) learning curves colored by minimal DFA size. **C:** $`\log_{10}`$ training iterations to 3% word error versus minimal DFA size ($`R^2 = 0.92`$). **D:** Closed-loop PC variance spectra colored by DFA size. **E:** Representative 100-timestep hidden-state activation rasters (units hierarchically clustered per panel) from DFA = 4 to DFA = 49, showing decreasing mean pairwise unit correlation ($`\langle\lvert r\rvert\rangle`$: 0.37 → 0.21).

Comparing population cosine geometry against single-unit selectivity across the 50 vocabularies directly illuminates the geometric consequence of this dimensionality expansion (**Figure 9**). At the population level (**Figure 9A–B**), within-label cosine similarity remains highest for **minimal DFA state** (≈ 0.70–0.85 across DFA 7–49), intermediate for current character (≈ 0.41) and position features (≈ 0.28–0.40), and near the label-shuffled baseline for **word identity** (≈ 0.00–0.10). Meanwhile, between-label cosine similarity increases from negative values (≈ −0.35, reflecting near-antipodal spacing of few states) toward near-orthogonality (≈ 0.05) as more DFA states pack into $`\mathbb{R}^{100}`$. Together with the flattening PC spectra and declining pairwise unit correlations in **Figure 8D–E**, this shift toward near-zero between-state cosine similarity shows that the network accommodates growing finite-state automata by decorrelating activity and organizing distinct predictive states into approximately orthogonal population subspaces—mirroring the orthogonalized state-machine geometry recently observed in hippocampal CA1 (Sun et al., 2025). At the single-unit level (**Figure 9C–D**; DFA ≥ 10), the feature ranking flips: **DFA state exhibits the lowest mean single-unit peak-vs-rest SI (≈ 0.34, flat across DFA)**—below character (≈ 0.37), word identity, and position (≈ 0.44). This pattern reflects distributed combinatorial coding, in which individual units participate across multiple DFA states; meanwhile, per-run mean single-unit word selectivity shows a downward trend as DFA size increases (≈ 0.42 → 0.37).

![Population cosine geometry and single-unit selectivity vs minimal DFA size](paper/figures/compare/fig_mixed_cosine_2x2.jpg)

**Figure 9.** Population state-packing geometry versus single-unit selectivity across minimal DFA size (50 mixed vocabularies). **A–B:** Within-label (**A**) and between-label (**B**) cosine similarity of condensed hidden states (open circles / dashed curves = label-shuffled controls). Minimal DFA state maintains the highest population coherence across the complexity range as between-state geometry shifts from antipodal to near-orthogonal packing. **C–D:** Pooled single-unit SI densities (**C**) and per-run mean SI versus minimal DFA size (**D**; DFA ≥ 10). Because DFA states are encoded combinatorially across units, DFA exhibits the lowest mean single-unit peak selectivity despite having the highest population coherence, while mean word-identity SI slopes downward with DFA size.

Stratifying linear readouts across low-to-mid complexity (DFA 4–29, $`n = 25`$) and high complexity (DFA 29–49, $`n = 25`$; **Figure 10A**) confirms that the multiplexed representation observed on the eight-word lexicon (**Figure 7**) generalizes across the 50 vocabularies. In both bins, **minimal DFA state** is the fastest-saturating, lowest-dimensional linear readout, and position-from-end closely follows its declining DFA oracle (≈ 0.95 → 0.85). Simultaneously, current character, position-from-beginning, and word identity all rise well above their respective DFA-state oracles as more dimensions are included—with character and onset position surpassing their oracles within ~5–10 PCs, and **word identity** staying low across the first 4–6 PCs before climbing above its oracle over ~15–20 PCs.

Tracking readouts over early normalized training progress (0.00–0.21, during which word error falls from ~1.0 to ~0.08–0.20; **Figure 10B**) reveals distinct **learning timescales across subspaces**. Within the dominant **3-PC subspace**, DFA state, position, and character rise quickly as word error drops, whereas **word identity stays flat below its DFA-state oracle** (~0.05–0.10) throughout this early acquisition window. Within the **15-PC subspace**, character and position-from-beginning rapidly surpass their DFA-state oracles alongside DFA state, while word identity climbs more gradually above its oracle and plateaus near ~0.50 in high-DFA lexicons.

![Linear readouts by DFA bin across dimensions and over learning progress](paper/figures/compare/fig_mixed_decoding_stacked.jpg)

**Figure 10.** Multiplexed linear readout scaling and early learning-stage trajectories across 50 mixed vocabularies binned by minimal DFA size (DFA 4–29 vs. DFA 29–49; dashed colored lines = mean DFA-state oracle). **A (top):** Final chance-corrected readout accuracy versus top-$`k`$ PCs (upper row) and random subsets of $`k`$ neurons (lower row). **B (bottom):** Readout trajectories over early normalized training progress (0.00–0.21) using 3 PCs (upper row) versus 15 PCs (lower row), alongside word error (dashed grey). Position-from-end tracks its DFA-state oracle closely, whereas character, position-from-beginning, and word identity all exceed their oracles at progressively higher dimensionalities and distinct learning rates.

---

### 3.6 Exploratory implementational observations: Synaptic weights and recurrent motifs across DFA complexity

To explore how Marr’s (1982) implementational level co-varies with lexical complexity in these networks, we examined learned input ($`W_{xh}`$), recurrent ($`W_{hh}`$), and readout ($`W_{\text{out}}`$) weights across the 50 mixed vocabularies ($`H = 100`$, seed 1, dropout $`p = 0.25`$).

Relative to random initialization, trained matrices display **letter-columnar structure** in $`W_{xh}`$ and **locally clumped blocks** in $`W_{hh}`$ (**Figure 11A**), most visible in small-DFA networks (e.g., DFA = 8, 9) and finer-grained at larger DFA sizes (DFA = 13 and above). Across all 50 lexicons, signed weight densities shift in opposite directions across the two pathways (**Figure 11B**): larger minimal DFAs are associated with broader $`W_{xh}`$ distributions and narrower $`W_{hh}`$ distributions concentrated around zero.

![Clustered weight matrices and signed weight distributions across DFA size](paper/figures/main/fig_weight_matrices_labeled.jpg)

**Figure 11.** Input ($`W_{xh}`$) and recurrent ($`W_{hh}`$) weight matrices and signed weight densities across minimal DFA size ($`H = 100`$, seed 1). **A:** Hierarchically clustered $`W_{xh}`$ (top) and $`W_{hh}`$ (bottom) at random initialization versus trained lexicons of DFA sizes 8 (3 words), 9 (2 words), and 13 (5 words) on a shared signed-symmetric log color scale. **B:** Signed weight density curves across all 50 mixed vocabularies colored by DFA size; larger DFAs show broader $`W_{xh}`$ densities and sharper $`W_{hh}`$ densities around zero.

Across 12 quantitative synaptic and directed-graph metrics plotted against minimal DFA size, clear empirical associations appear (**Figure 12**):

- **Synaptic norms and input–recurrent ratio (Figure 12A)**: Input norm $`\lVert W_{xh}\rVert_F`$ ($`R^2 = 0.91`$, ≈ 10 → 27) and readout norm $`\lVert W_{\text{out}}\rVert_F`$ ($`R^2 = 0.91`$, ≈ 3 → 9) rise with DFA size, whereas recurrent norm $`\lVert W_{hh}\rVert_F`$ drops from small automata (≈ 18–23) to a plateau near ≈ 8 above DFA ≈ 15 ($`R^2 = 0.77`$). Together, these changes yield a steep rise in the **input-to-recurrent ratio** $`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$ (≈ 0.4 → 3.3, $`R^2 = 0.95`$).
- **Input drive, input-tuning breadth, and global graph sparsity (Figure 12B)**: Mean per-unit **input-drive fraction** rises from ≈ 0.55 to ≈ 0.89 ($`R^2 = 0.94`$), while $`W_{xh}`$ **top-1 letter mass** declines from ≈ 0.54 to ≈ 0.12 ($`R^2 = 0.96`$), indicating that hidden units shift from narrow single-character input weights at low DFA toward broader, mixed-character input profiles at high DFA. On the mean-thresholded strong-$`\lvert W_{hh}\rvert`$ digraph, global **edge density declines** (≈ 0.43 → 0.39, $`R^2 = 0.76`$) alongside a modest reduction in undirected **mean shortest path length** (≈ 1.575 → 1.545, $`R^2 = 0.66`$).
- **Recurrent dyad and triad motifs (Figure 12C)**: Controlling for edge density ($`q = 0.75`$ threshold), recurrent connectivity shows higher proportions of **asymmetric (unidirectional) dyads** (≈ 0.845 → 0.90, $`R^2 = 0.66`$) alongside lower proportions of **mutual (reciprocal) dyads** (≈ 0.155 → 0.10, $`R^2 = 0.66`$), while **feedforward triples** ($`i \to j \to k, i \to k`$) rise from ≈ 0.08 to ≈ 0.14 ($`R^2 = 0.78`$) and **3-node directed cycles** ($`i \to j \to k \to i`$) decline from ≈ 0.066 to ≈ 0.041 ($`R^2 = 0.81`$).

Because this sweep evaluates a single random seed under fixed hidden-state dropout ($`p = 0.25`$) and co-varying alphabet size, these structural associations are best viewed as exploratory circuit-level hypotheses: multi-seed replication and regularization ablations will be required to separate complexity-driven remodeling from dropout or alphabet effects (Section 4.4).

![Quantitative scaling of weight norms, graph structure, dyad motifs, and triad motifs vs minimal DFA size](paper/figures/main/fig_weight_motifs_3x4.jpg)

**Figure 12.** Exploratory scaling of synaptic norms, input drive, and recurrent digraph structure with minimal DFA size (50 mixed vocabularies, $`H = 100`$, seed 1; point color = number of words; black curves = best-fitting monotonic trends with $`R^2`$ inset). **A (Synaptic norms):** $`\lVert W_{xh}\rVert_F`$, $`\lVert W_{hh}\rVert_F`$, $`\lVert W_{\text{out}}\rVert_F`$, and $`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$. **B (Input drive & recurrent graph structure):** per-unit mean input-drive fraction, $`W_{xh}`$ top-1 letter mass, mean-thresholded digraph density, and mean shortest path length. **C (Recurrent dyad & triad motifs, $`q = 0.75`$):** asymmetric dyad, mutual dyad, feedforward triple, and 3-node cycle rates. Larger minimal DFAs co-occur with stronger distributed input drive and higher rates of asymmetric dyads and feedforward triples alongside fewer reciprocal cycles.

---

## 4. General Discussion

### 4.1 Positioning predictive equivalence states alongside transition and chunking accounts

Cognitive theories of statistical learning have frequently contrasted **local transitional-probability tracking** (Saffran et al., 1996; Aslin et al., 1998) with **explicit word-chunk or Bayesian lexicon extraction** (Perruchet & Vinter, 1998; Goldwater et al., 2009; Frank et al., 2010; French et al., 2011). The **predictive-automaton framework** outlined here proposes an alternative representational architecture grounded in online next-token prediction: the states of the vocabulary’s **minimal deterministic finite automaton (minimal DFA)** form the dominant low-dimensional backbone of a multiplexed population code.

This perspective accounts for key phenomena emphasized by both existing traditions while making distinct empirical predictions (**Table 1**). Boundary-locked drops in transitional probability (**Figure 3B**) arise directly at minimal-DFA accept states without a dedicated TP-threshold mechanism. At the same time, the network generates valid variable-length, overlapping words (**Figure 3A**) while supporting a **multiplexed representation** across subspaces: minimal DFA states and countdown position-from-end organize the dominant low-dimensional geometry (**Figures 4–5**), words unfold as directed loops returning to a shared boundary hub (**Figure 6**), and multiple additional lexical variables—current character, onset-referenced position, and word identity—coexist simultaneously in the population above the DFA-state oracle (**Figures 7, 10**), emerging at distinct dimensionalities and learning stages. A single predictive recurrent representation can thus carry both the minimal predictive state needed for online anticipation and richer lexical and positional information accessible to downstream readouts.

### 4.2 Biological recurrence, orthogonalized state machines, and sequence theory

A major motivation for grounding statistical learning in recurrent neural networks is biological: cortical and hippocampal microcircuits are densely recurrent dynamical systems that compute over time by evolving internal population states in response to incoming sensory streams (Buonomano & Maass, 2009; Sussillo & Barak, 2013; Mante et al., 2013; Barak, 2017; Vyas et al., 2020). Our findings connect directly to recent in vivo evidence from the hippocampus showing that learning structured sequential tasks drives neural populations to decorrelate and form an **orthogonalized state machine**—a biological finite-state automaton in which distinct latent states occupy nearly orthogonal subspaces (Sun et al., 2025).

In our next-character RNNs, expanding the lexicon’s minimal DFA state count produces a closely related geometric mechanism: unit time courses progressively decorrelate ($`\langle\lvert r\rvert\rangle`$: 0.37 → 0.21), closed-loop population dimensionality expands across more principal components (**Figure 8**), and between-state cosine similarity moves toward zero (**Figure 9**). This dimensionality expansion via decorrelation is an important computational result in its own right: it illustrates how a continuous recurrent circuit stores a growing finite-state machine while minimizing interference among distinct predictive contexts. At the same time, an informative distinction emerges at the single-unit level. Whereas hippocampal CA1 in Sun et al. (2025) developed sparse single-neuron "state cells" captured by Hebbian and clone-structured models, our dense $`\tanh`$ RNNs trained with BPTT achieve population-level near-orthogonality through **distributed mixed selectivity** (yielding low single-unit peak-vs-rest SI for DFA despite high population coherence; **Figure 9**). Comparing whether biological circuits rely on sparse state cells in hippocampus versus distributed mixed-selectivity state machines in neocortex—and how learning rules (Hebbian vs. error-driven) shape that trade-off—is a compelling open question for cognitive neuroscience.

More broadly, our framework builds directly on **Cleeremans, Servan-Schreiber, and McClelland (1989)**, who established that simple recurrent networks trained on next-symbol prediction internalize finite-state automaton states, and **Elman (1990)**, who showed that next-character prediction errors peak at word boundaries—together with formal predictive-state theory ($`\varepsilon`$-machines and predictive state representations; Crutchfield & Young, 1989; Littman et al., 2001) and recent mechanistic analyses of belief-state and automaton geometry in Transformers (Liu et al., 2023; Shai et al., 2024).

While Cleeremans et al. (1989) demonstrated finite-state representation in SRNs prior to the statistical-learning paradigm of Saffran et al. (1996) and outside the debate between transitional probabilities and lexical chunking, applying that automaton principle directly to unsupervised word segmentation yields a concrete, testable theory of statistical learning. Building on this foundation, our analyses (1) quantitatively evaluate minimal-DFA geometry alongside competing lexical codes (word identity, position-from-beginning, position-from-end, and current character) in overlapping variable-length lexicons, showing that minimal DFA anchors the dominant low-dimensional manifold while multiple lexical variables coexist across broader subspaces; (2) introduce the **DFA-state oracle** to separate features inherited from automaton state from features multiplexed beyond it, revealing distinct subspace dimensionalities, early learning timescales, and an inverted population-versus-single-unit selectivity ranking; (3) characterize complexity scaling across **50 heterogeneous mixed-length English vocabularies** ($`H = 100`$, DFA sizes 4–49), identifying dimensionality expansion via unit decorrelation and near-orthogonal state packing; and (4) document exploratory associations between minimal DFA complexity, synaptic weight balance, and directed recurrent microcircuit motifs.

### 4.3 Testable predictions for behavioral experiments and cognitive neuroscience

The trained RNN serves here as a minimal computational model and hypothesis generator, yielding five concrete predictions for empirical studies of statistical learning:

1. **Behavioral minimal-DFA complexity prediction**: Artificial-language experiments typically manipulate word count, word length, or pairwise TP contrast. Our framework predicts that when lexicon size and word-length distribution are matched—as in Vocabulary A (`bat, bake, bank`, DFA = 6) versus Vocabulary B (`hat, hate, late`, DFA = 8; **Figure 1**)—**minimal DFA state count** should predict human acquisition difficulty and segmentation performance better than word count or word length alone.
2. **Prospective cross-word convergence, dimensionality expansion, and decorrelation in neural activity**: In MEG, ECoG, fMRI, or large-scale electrophysiological statistical-learning studies using overlapping variable-length artificial languages (auditory analogues of the `-ate`/`-at` lexicon), representational similarity analysis (RSA) should reveal stronger clustering by **predictive equivalence state** and **position-from-end** than by word identity or position-from-beginning—converging with empirical evidence for predictive sequence representations across human auditory cortex and hippocampus (Schapiro et al., 2013, 2017; Batterink & Paller, 2017; Henin et al., 2021; Heilbron et al., 2022; Gwilliams et al., 2022). Moreover, comparing exposure to lexicons with larger versus smaller minimal DFAs should produce measurable **population decorrelation, higher neural dimensionality, and increasingly orthogonal state geometry** (**Figures 8, 9**), extending the hippocampal orthogonalized state-machine findings of Sun et al. (2025) to unsupervised statistical word segmentation.
3. **Multiplexed subspace and learning-stage dissociation**: Across early exposure, neural decodability of predictive state, boundary countdown, current element, and onset position should rise rapidly alongside behavioral acquisition in low-to-moderate dimensional subspaces, while word-identity decoding should emerge more gradually and reside primarily in higher-order, lower-variance dimensions above the predictive-state oracle (**Figure 10B**).
4. **Separating multiplexed features with the Predictive-State Oracle**: Individual units in a predictive-automaton RNN exhibit clear single-unit tuning for word onset, countdown position, and word-averaged activity (**Supplementary Figure S1**), and mean single-unit peak selectivity ranks DFA lowest even though DFA dominates population cosine similarity (**Figure 9**). Comparing linear decoding against a **predictive-state (DFA) oracle** offers a practical benchmark for systems neuroscience: it separates features genuinely multiplexed in the population beyond automaton state (such as character, onset position, and high-dimensional word identity in **Figures 7 and 10**) from features inherited solely as statistical correlates of optimal prediction (such as position-from-end, which tracks its DFA oracle closely).
5. **Exploratory microcircuit motif hypothesis**: If the weight-graph trends observed in our single-seed RNN sweep (**Figure 12**) generalize to biologically constrained circuits, neural networks adapted to higher-branching sequential regularities should show lower rates of reciprocal dyads and 3-node cycles alongside higher rates of asymmetric dyads and feedforward triad motifs—offering a potential functional angle on non-random motif enrichment reported in mammalian cortical connectomes (Song et al., 2005; Perin, Berger, & Markram, 2011; Brunel, 2016; Reimann et al., 2017).

### 4.4 Limitations and future directions

Several simplifications define the scope of this work and point to concrete follow-up studies. First, our streams use discrete, noiseless one-hot characters with uniform word frequencies, omitting acoustic variability, coarticulation, prosody, and Zipfian word-frequency distributions; extending the framework to noisy continuous inputs and stochastic grammars naturally generalizes minimal DFAs to continuous belief-state ($`\varepsilon`$-machine) manifolds. Second, our focus here is on characterizing representational geometry, scaling, and circuit properties of next-character RNNs; direct head-to-head quantitative evaluations against PARSER, TRACX, and Bayesian segmentation models across classic behavioral probes (e.g., Saffran et al., 1996; Aslin et al., 1998; Frank et al., 2010) remain an essential next step. Third, single-layer vanilla RNNs trained via BPTT are abstractions that omit cortical constraints such as Dale’s law (segregated excitatory and inhibitory populations) and local synaptic plasticity; evaluating E/I-constrained RNNs and alternative sequence architectures (such as Transformers) will clarify which predictions stem generally from next-token prediction and which depend on recurrent dynamics. Fourth, in our 50-vocabulary sweep, word count and alphabet size co-vary with minimal DFA size, and the weight-motif analyses reflect a single seed trained with dropout ($`p = 0.25`$); dedicated fixed-alphabet controls, matched-word-count comparisons, multi-seed replications, and dropout ablations are needed to isolate the causal drivers of both dimensionality scaling and input-versus-recurrent weight remodeling.

Overall, framing statistical learning through minimal predictive-equivalence states connects a single unsupervised objective—online next-token prediction—to emergent boundary uncertainty, a multiplexed representation anchored by minimal DFA geometry, dimensionality expansion through unit decorrelation and near-orthogonal state packing, and exploratory microcircuit motif trends, offering a coherent set of hypotheses for behavioral and neurophysiological tests.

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

![Exemplar selective hidden units for each lexical feature](paper/figures/demo/fig_example_units.jpg)

**Supplementary Figure S1.** Top exemplar hidden units for each lexical feature on a shared corpus window of the eight-word `-ate`/`-at` lexicon (left: activation lollipop traces colored by feature category; right: category means ± s.d.). Individual units exhibit clear tuning for word onset (`h39`), countdown position (`h32`), and word-averaged activity (`h6`).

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
