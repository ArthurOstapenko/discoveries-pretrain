# Hierarchical Document-Frequency Calibrated Memory Fusion (`HDCM-Fusion`)

**Author:** Arthur Ostapenko (@ArthurOstapenko)  
**Category:** Post-Training Corpus Memory Indexing & Probabilistic Fusion  
**Compatibility:** Zero full retraining; CPU-built exact count indexes + lightweight post-hoc calibration gate (`~35K` params)  
**Compute & Parameter Cost:** `0.00 PF` for CPU index builds; `~0.08 PF` for post-hoc gate & HMM calibration  
**Compliance:** Strictly intra-document causal, batch-independent (`B=1 == B>1`), zero persistent cross-forward state, strict `<= 500k` prefix compliance per checkpoint cut

---

## 1. Problem Statement

External exact n-gram count memories provide substantial bits-per-byte (BPB) improvements in compute- and data-constrained multilingual language models, whether trained jointly with the backbone (orders `3..7`) or attached post-hoc. However, current exact-memory implementations suffer from **five structural limitations**:

1. **Flat linear competition across overlapping orders:** When a 7-gram context matches, its 3-, 4-, 5-, and 6-gram suffixes also match simultaneously. Feeding all orders symmetrically into a flat convex mixture $`p_{\text{mix}} = w_0 p_{\text{net}} + \sum_k w_k p_k`$ causes shorter, noisier orders to dilute sharper long-context matches unless the gate expends capacity suppressing every lower order.
2. **Linear mixture dilution vs. log-linear consensus:** Convex linear averaging $`w_0 p_{\text{net}} + w_1 p_{\text{mem}}`$ cannot sharpen probability when the neural model and an exact long-context memory independently agree on a candidate, and caps a high-confidence minority-language specialist memory (`eu`/`gl`/`ca`) whenever the base model assigns a diffuse prior.
3. **Blindness to single-document bursts (`df` vs. `B`):** Thresholding solely on raw token count $`B \ge 2`$ admits n-grams that occurred 5 times inside a *single* repetitive document as if they were 5 independent cross-corpus confirmations—amplifying corpus-specific artifacts and training-set memorization.
4. **Missing coverage & uncertainty signals in joint-trained gates:** Jointly trained n-gram gates omit neural output entropy $`H_t`$, peak log-prob $`\ell_{\max}`$, and top-1/top-2 margin $`\Delta_{12}`$ (to avoid materializing full `[B, T, V]` probabilities during chunked training), and typically omit selective bigrams (`r2_sel`), long 8-grams (`r8`), and case/accent-folded canonical backoff orders (`c3..c6`).
5. **Static or window-blind online calibration:** Either the n-gram mixture weights have no online per-document Bayesian adaptation at all, or online tracking treats the start of a mid-document rolling evaluation window (`loglikelihood_rolling`) identically to a true document start after `<eos>`.

---

## 2. Core Idea

**Hierarchical Document-Frequency Calibrated Memory Fusion (`HDCM-Fusion`)** replaces flat linear n-gram mixing with a four-part calibrated fusion architecture:

1. **Expanded Burst-Aware Exact Index (`CPU-built`, `0` training FLOPs):** Augments existing raw orders with selective bigrams (`r2_sel`), `r8`, and canonical lowercased/accent-folded backoff orders (`c3..c6`), while storing **distinct-document count `df`** alongside total count `B`, saved continuation sum `S`, and top continuation count `M`. The burstiness ratio $`\text{df} / B \in (0, 1]`$ cleanly separates cross-corpus regularities from single-document bursts.
2. **Longest-Hit Primary / Backup Cascade (`provider` vs. `altpred`):** For each view (raw and canonical), deterministically selects the longest hitting order (`provider`, $`k^*`$) and second-longest hitting order (`altpred`, $`k_{\text{alt}}`$) rather than mixing all overlapping orders equally, with confidence hysteresis governed by $`(\log(1+\text{df}), \text{df}/B, S/B, M/B)`$.
3. **Surprise-Calibrated Sparse-Support Product-of-Experts (PoE):** Combines $`P_{\text{net}}`$, `provider`, and `altpred` via a hybrid linear + log-linear sparse-support consensus strictly over the active memory support $`\mathcal{S}_t`$ ($`O(|\mathcal{S}_t|)`$ work, exact full-vocab normalization), incorporating a **relative-surprise boost** when the specific `provider` strongly concentrates on a rare token unexpected by the coarser `altpred` / base prior.
4. **Window-Boundary-Aware 2-Factor Sticky Causal HMM:** Tracks online document-level reliability separately for (a) multi-occurrence count memory (`r/c`) and (b) single-occurrence phrase memory, using a Markov persistence transition $`\rho_{\text{stay}}`$ rather than a static whole-document product, and initializing the prior at $`t = 0`$ differently depending on whether position 0 is a true `<eos>` boundary or a mid-document rolling continuation.

---

## 3. Exact Mathematical Formulation

### 3.1 Document-Frequency (`df`) Augmented Exact Tables
During CPU table construction over the strictly causal prefix `[0, N_cut)` (never crossing `eos = 1`), assign each intra-document segment a monotonic document ID `doc_id`. For every valid context hash $`h`$ at order $`o`$:
- $`B(h)`$: total raw occurrences of context $`h`$.
- $`\text{df}(h)`$: count of **distinct** `doc_id`s containing context $`h`$ (`1 <= df(h) <= B(h)`).
- $`S(h) = \sum_{v \in \mathcal{S}(h)} A(h, v)`$: sum of saved continuation counts ($`A \ge \text{minc}`$).
- $`M(h) = \max_{v \in \mathcal{S}(h)} A(h, v)`$: top continuation count (unanimity $`M/B`$).

Recommended table layout (strictly `<eos>`-masked):
- **Raw stream (`R`):** `r2_sel` (retained only where $`\text{df} \ge 4`$ and $`M/B \ge 0.25`$ for compact size), `r3..r7` (already present in joint models, augmented with `df`), and `r8` ($`\text{minc} = 2`$).
- **Canonical stream (`C`, NFKC + casefold + accent-folded):** `c3, c4, c5, c6` ($`\text{minc} = 2`$, $`\text{df} \ge 2`$ for `c3..c4`).

### 3.2 Hierarchical `provider` / `altpred` Cascade
Within each stream $`s \in \{\text{raw}, \text{canon}\}`$ ordered by context length $`o_1 < \dots < o_K`$:
1. Let $`h_k \in \{0, 1\}`$ indicate a valid intra-document hit (`dlen >= o_k` and $`S_k > 0`$).
2. Define the **primary (`provider`)** and **backup (`altpred`)** indices:

```math
k^*_s = \max \{k : h_k = 1\}, \qquad k^{\text{alt}}_s = \max \{k < k^*_s : h_k = 1\}
```

(with fallback to `0` = neural base if none exists).
3. Compute a smooth **provider confidence gate** incorporating document dispersion:

```math
\omega_{s} = \sigma\!\bigl(a_s \log(1 + \text{df}_{k^*}) + b_s \frac{\text{df}_{k^*}}{B_{k^*}} + c_s \frac{M_{k^*}}{B_{k^*}} + d_s \frac{S_{k^*}}{B_{k^*}} - \theta_s\bigr) \in (0, 1).
```

Single-document artifacts ($`\text{df}=1, B=10 \Rightarrow \text{df}/B = 0.1`$) automatically yield low $`\omega_s`$ and gracefully fall back toward `altpred` ($`k^{\text{alt}}_s`$) and the neural distribution.

### 3.3 Uncertainty-Conditioned Gate + Sparse-Support PoE with Relative-Surprise Boost
At inference (and post-hoc calibration on cached features), extract base neural uncertainty statistics from normalized FP32 log-probs $`\ell_t = \log P_{\text{net}}(\cdot \mid h_t)`$:
- Entropy $`H_t = -\sum_v p_t(v) \ell_t(v)`$,
- Peak log-prob $`\ell_{\max, t} = \max_v \ell_t(v)`$,
- Top-1/Top-2 margin $`\Delta_{12, t} = \ell_{(1), t} - \ell_{(2), t}`$,
- Document position feature $`\log(1 + \text{dlen}_t)`$ and blunt-window indicator $`b_{\text{mid}} = \mathbb{1}[x_0 \neq \text{eos}]`$ (for rolling evaluation windows starting mid-document).

Let the consolidated sparse empirical distribution for stream $`s`$ be $`q_s(v) = (1 - \lambda_s) q_{k^*}(v) + \lambda_s q_{k^{\text{alt}}}(v)`$ with escape probability $`u_s = 1 - \sum_{v \in \mathcal{S}_s} q_s(v)`$, supported on the tiny sparse set $`\mathcal{S}_t = \mathcal{S}_{\text{raw}} \cup \mathcal{S}_{\text{canon}}`$ (typically $`|\mathcal{S}_t| \le 32`$).

First compute the discounted empirical back-off probability on $`\mathcal{S}_t`$:

```math
\tilde{q}_s(v) = q_s(v) + u_s\,p_{\text{net}}(v), \qquad \forall v \in \mathcal{S}_t.
```

Then fuse via a **Hybrid Linear + Sparse-Support Log-Linear (PoE) Residual** on $`\mathcal{S}_t`$ only:
1. For tokens $`v \notin \mathcal{S}_t`$, the unnormalized logit stays strictly $`\ell_{\text{net}}(v)`$ (zero full-vocab matmul!).
2. For tokens $`v \in \mathcal{S}_t`$, define the exact **relative-surprise excess** of the specific `provider` over the coarser backup (`altpred` or base):

```math
\delta^{\text{surp}}_s(v) = \mathrm{clip}\!\left(\log\frac{\tilde{q}_{k^*}(v) + \epsilon}{\tilde{q}_{k^{\text{alt}}}(v) + \epsilon},\; -3.0,\; +3.0\right).
```

3. Compute the log-space fused score on $`v \in \mathcal{S}_t`$:

```math
z_{\text{fused}}(v) = \ell_{\text{net}}(v) + \sum_{s \in \{\text{raw}, \text{canon}\}} \Bigl[\beta_s(x_t)\,\log\frac{\tilde{q}_s(v)}{p_{\text{net}}(v)} + \kappa_s(x_t)\,\delta^{\text{surp}}_s(v)\Bigr]
```

where $`\beta_s(x_t) \in [0, 1]`$ and $`\kappa_s(x_t) \in [0, 0.25]`$ are predicted by a small 2-layer MLP (`64` hidden units) over `[H_t, lmax, margin, log1p(dlen), b_mid, provider/altpred stats]` plus a strongly L2-regularized linear projection from `rms_norm(x_final)` (zero-initialized).
4. Exact full-vocabulary normalization in $`O(|\mathcal{S}_t|)`$ without touching tokens outside $`\mathcal{S}_t`$:

```math
\Delta Z_t = \sum_{v \in \mathcal{S}_t} \bigl(e^{z_{\text{fused}}(v)} - e^{\ell_{\text{net}}(v)}\bigr), \qquad \log Z_t = \log\bigl(1 + \Delta Z_t\bigr)
```

(implemented stably in log-space via `logsumexp` over $`\mathcal{S}_t`$ and the complement mass $`1 - \sum_{v \in \mathcal{S}_t} p_{\text{net}}(v)`$).

Notice that when $`\beta_s \in (0, 1)`$ and $`\kappa_s = 0`$, $`P_{\text{fused}}(v) \propto P_{\text{net}}(v)^{1-\beta} \tilde{q}_s(v)^{\beta}`$ is an exact **Sparse-Support Product-of-Experts**: when both $`P_{\text{net}}`$ and $`\tilde{q}_s`$ favor $`v`$, their consensus sharpens above linear averaging; when $`\kappa_s > 0`$, a high-`df`, high-unanimity long match on a rare token (`eu/gl/ca` or legal/Wiki entity) cleanly overrides a diffuse base prior.

### 3.4 Rolling-Window-Aware Sticky Causal HMM Posterior
Rather than using fixed static memory multipliers across an entire document, maintain a discrete grid of $`G = 6`$ confidence-odds states $`r \in \{0.0, 0.35, 0.70, 1.0, 1.5, 2.2\}`$ with sticky Markov transition matrix:

```math
T_{i \to j} = \rho_{\text{stay}}\,\mathbb{1}[i = j] + \frac{1 - \rho_{\text{stay}}}{G - 1}\,\mathbb{1}[i \neq j], \qquad \rho_{\text{stay}} \approx 0.94.
```

At each strictly intra-document step $`t \to t+1`$ (resetting to prior $`\pi_0`$ at every `eos` boundary):
- Update belief $`\pi_t \in \Delta^{G-1}`$ via standard forward HMM filtering using the observed likelihood of $`x_{t+1}`$ under each state's scaled gate $`\beta_s^{(g)} = r_g \beta_s`$:

```math
\tilde{\pi}_{t+1}(j) = \Bigl(\sum_{i=1}^{G} \pi_t(i)\,T_{i \to j}\Bigr)\cdot P^{(j)}_{\text{fused}}(x_{t+1} \mid x_{\le t}), \qquad \pi_{t+1} = \frac{\tilde{\pi}_{t+1}}{\sum_k \tilde{\pi}_{t+1}(k)}.
```

- **Rolling-Window Boundary Prior:** When $`t = 0`$ begins at `eos` (`x_0 == eos`), initialize $`\pi_0 = \pi_{\mathrm{doc\_start}}`$ (higher uncertainty); when $`t = 0`$ starts mid-document (`x_0 != eos`, common in `loglikelihood_rolling`), initialize $`\pi_0 = \pi_{\mathrm{mid\_win}}`$ (flatter prior that adapts faster over the first 20–50 context tokens).
- At position $`t`$, form the posterior-averaged multiplier $`\bar{r}_t = \sum_{g=1}^{G} \pi_t(g)\,r_g`$ strictly from transitions $`< t`$. Because $`G = 6`$ and $`T = 1000`$, this runs in `< 0.3 ms` per batch in FP64/FP32.

---

## 4. Calibration Protocol & Leave-Chunk-Out Safety

When applying `HDCM-Fusion` on top of a frozen model (especially one already trained jointly with `r3..r7` tables):
1. **Strict Disjointness (Leave-Chunk-Out Tables):** Select `~3,000–4,000` calibration rows from the **once-seen training region** (e.g., `[265k..499k)` for a 1.5-epoch run over 500k rows) so the frozen neural backbone has minimal memorization bias. Build temporary calibration tables that **exclude the calibration rows' chunks** so zero self-hits occur during gate fitting.
2. **Metric-Aligned Loss & Fixed Temperature:** Optimize the exact weighted BPB surrogate (40/20/20/20 language weights + byte-rate alignment, masking `eos`) with **global neural temperature fixed at $`\tau \equiv 1.0`$** and 4-fold cross-validation + strong L2 decay (`2e-2`) on the hidden-state projection.
3. **Zero-Loss Table Swap:** Once gate weights and HMM parameters are frozen, swap the temporary leave-chunk-out tables for the full causal prefix tables (`[0, 500k)` at `ck_075/ck_100`; `[0, cut_rows)` at earlier cuts) with zero further gradient steps.

---

## 5. Hard Constraints & Resource Budget

| Dimension | Specification |
|---|---|
| **Causality & Batch Invariance** | 100% intra-document masked (`dlen >= o`, `y != eos`, HMM reset on `eos`); zero cross-batch stats. |
| **Calibration FLOPs** | `0.00 PF` for CPU table construction; `~0.08 PF` for gate + HMM fitting on cached forward features (`~35K` params). |
| **Storage Footprint** | Adding `df` (uint16/int32) + `r2_sel, r8, c3..c6` adds ~0.6–1.1 GB in read-only integer buffers (zero active neural FLOPs). |
| **Expected Impact** | `−1.0 to −2.2 mBPB` over static linear `r3..r7` gating, with strongest gains on `EU`, `GL`, `CA`, and long official-bulletin / Wikipedia documents. |
