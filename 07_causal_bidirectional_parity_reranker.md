# Causal Bidirectional Parity Reranker (`CBPR`)

**Author:** Arthur Ostapenko (@ArthurOstapenko)  
**Category:** Post-Training Output Refinement — Two-Step Forward-Backward Consistency Scoring  
**Compatibility:** Zero full retraining; attaches on top of frozen `(h_{t-2}, h_{t-1}, W_head, W_tok)` and evaluates strictly over the causal `Top-32` candidate set  
**Compute & Parameter Cost:** `~250K` learnable parameters (`~0.35 PF` calibration FLOPs; zero $`O(V^2)`$ sums, `< 2%` FP32 eval overhead)  
**Compliance:** Strictly intra-document causal (uses only $`h_{\le t}`$ and $`x_{\le t}`$), batch-independent (`B=1 == B>1`), zero persistent cross-forward state, exact FP32 normalization

---

## 1. Problem Statement

Standard autoregressive language models score each candidate next token $`v = x_{t+1}`$ exclusively through a single 1-step forward conditional $`P_{\rightarrow}(v \mid x_{\le t})`$. It is widely assumed that evaluating a **backward transition probability** $`P_{\leftarrow}(x_t \mid x_{<t}, x_{t+1} = v)`$ to verify whether candidate $`v`$ is reciprocally consistent with the immediately preceding token $`x_t`$ either leaks future tokens or requires an intractable $`O(V^2)`$ partition function.

Yet on inflected multilingual text (`es/ca/gl/eu`), 1-step forward predictors frequently make local agreement or BPE-continuation errors (e.g., picking a token $`v`$ that looks plausible from $`h_t`$, even though given $`h_{t-1}`$ and $`v`$, the actual intervening token $`x_t`$ would have been very unlikely compared to alternatives).

---

## 2. Core Idea

**Causal Bidirectional Parity Reranker (`CBPR`)** exploits **exact Bayes-rule partition cancellation over the causal Top-$`K`$ candidate set $`\mathcal{C}_t`$ (`K = 32`)**:

By Bayes' theorem, for any candidate $`v \in \mathcal{C}_t`$ predicting $`x_{t+1}`$ given prefix $`x_{\le t}`$ (where $`x_t`$ is already causally observed!):

```math
P(x_{t+1} = v \mid x_{\le t}) = \frac{P(x_{t+1} = v \mid x_{<t})\cdot P(x_t \mid x_{<t}, x_{t+1} = v)}{P(x_t \mid x_{<t})}.
```

Crucially:
1. The denominator $`P(x_t \mid x_{<t})`$ is **constant across all candidates $`v \in \mathcal{C}_t`$** and cancels identically upon softmax normalization over $`\mathcal{C}_t`$!
2. Both factors in the numerator are **100% strictly causal at step $`t`$**:
   - The **2-step skip prior** $`P_{\text{skip}}(v \mid h_{t-1})`$ uses only the lagged frozen hidden state $`h_{t-1}`$ (predicting 2 steps ahead over $`\mathcal{C}_t`$).
   - The **backward consistency likelihood** $`P_{\leftarrow}(x_t \mid h_{t-1}, x_{t+1} = v)`$ scores the *already-observed* token $`x_t`$ conditioned on $`h_{t-1}`$ and hypothetical candidate $`v \in \mathcal{C}_t`$—restricted to the lagged candidate support $`\mathcal{A}_{t-1} = \mathcal{C}_{t-1}`$ (`M = 32`, already computed at step $`t-1`$!) plus a tail-anchored residual, eliminating any $`O(V^2)`$ sum!

Combining the standard 1-step forward distribution $`\ell^{(1)}_t(v)`$ with the Bayes-parity log-odds $`\ell^{(\text{BP})}_t(v)`$ inside the exact `LSE`-conserving `Top-32` partition catches local morphological, gender/number agreement, and BPE-boundary hallucinations without touching the frozen backbone.

---

## 3. Exact Mathematical Formulation

Let $`B`$ be batch size, $`T = 1000`$, $`d = 512`$, `eos = 1`, `doc = (ids == eos).cumsum(-1)`, and $`K = 32`$. Let $`h_t \in \mathbb{R}^{B \times T \times 512}`$ be the frozen final hidden state predicting $`x_{t+1}`$ (so $`h_{t-1}`$ predicts $`x_t`$).

### 3.1 Strictly Causal Lag Validity & Top-32 Support Partition
Define the intra-document lag-1 validity mask:

```math
\text{valid1}_t = \mathbb{1}[t \ge 1 \;\land\; \text{doc}_t = \text{doc}_{t-1} \;\land\; x_t \neq \text{eos} \;\land\; x_{t-1} \neq \text{eos}].
```

Whenever $`\text{valid1}_t = 0`$, `CBPR` outputs exact zero adjustment (identity with base logits).

From the frozen base normalized log-probabilities $`\ell_t \in \mathbb{R}^{V}`$, extract the causal Top-32 support $`\mathcal{C}_t = \{v_{t,1}, \dots, v_{t,32}\}`$ and its exact log-mass:

```math
u_{t, k} = \ell_t[v_{t, k}], \qquad L_{\text{in}, t} = \mathrm{logsumexp}_{k=1}^{32} u_{t, k}, \qquad \ell^{(1)}_{t, k} = u_{t, k} - L_{\text{in}, t}.
```

Similarly, from step $`t - 1`$ (strictly causal!), reuse the already-extracted lagged support $`\mathcal{A}_{t} = \mathcal{C}_{t-1}`$ of size 32 (ensuring the actually observed token $`x_t`$ is placed in slot 0 if $`x_t \notin \mathcal{C}_{t-1}`$, replacing slot 31, so $`x_t \in \mathcal{A}_t`$ always holds cleanly).

### 3.2 Compact Causal 2-Step Skip Head (`Skip-2`)
Using frozen lagged state $`\tilde{h}_{t-1} = \mathrm{RMSNorm}(h_{t-1})`$ and frozen output vectors $`W_{\text{head}}[\mathcal{C}_t] \in \mathbb{R}^{32 \times 512}`$ (zero new vocabulary tables!):

```math
q^{\text{skip}}_t = \tilde{h}_{t-1} + W_{s2}\,\mathrm{SiLU}(W_{s1}\,\tilde{h}_{t-1}) \in \mathbb{R}^{512} \qquad (512 \to 128 \to 512,\; 131\text{K params})
```

```math
s^{\text{skip}}_{t, k} = \frac{1}{\tau_{\text{skip}}}\,\langle q^{\text{skip}}_t,\; W_{\text{head}}[v_{t, k}] \rangle, \qquad \ell^{\text{skip}}_{t, k} = s^{\text{skip}}_{t, k} - \mathrm{logsumexp}_{k'=1}^{32} s^{\text{skip}}_{t, k'}.
```

### 3.3 Tail-Anchored Top-32 Backward Consistency Scorer (`Retro-1`)
For each hypothetical candidate $`v_{t, k} \in \mathcal{C}_t`$ ($`k = 1 \dots 32`$), we evaluate how well $`(h_{t-1}, v_{t, k})`$ explains the already-observed token $`x_t`$ relative to its 31 lagged competitors $`a \in \mathcal{A}_t`$:
1. Project frozen embeddings into a compact $`r = 64`$ bilinear space (`W_b_ctx`: `512 → 64`, `W_b_fut`: `512 → 64`, `W_b_mid`: `512 → 64`, total `~98K` params):

```math
c_t = W_{b,\text{ctx}}\,\tilde{h}_{t-1} \in \mathbb{R}^{64}, \qquad f_{t, k} = W_{b,\text{fut}}\,\mathrm{RMSNorm}(W_{\text{tok}}[v_{t, k}]) \in \mathbb{R}^{64}
```

```math
m_{t, j} = W_{b,\text{mid}}\,\mathrm{RMSNorm}(W_{\text{tok}}[a_{t, j}]) \in \mathbb{R}^{64} \quad (j = 1 \dots 32).
```

2. Fuse $`(c_t, f_{t, k})`$ via a lightweight gated interaction $`g_{t, k} = \mathrm{RMSNorm}(c_t + f_{t, k} + c_t \odot f_{t, k}) \in \mathbb{R}^{64}`$, and score all $`32`$ lagged competitors $`a_{t, j} \in \mathcal{A}_t`$ in one tiny `[B*T, 32, 64] @ [B*T, 64, 32]` batched matmul:

```math
r_{t, k, j} = \ell_{t-1}[a_{t, j}] + \gamma_{\text{ret}}\,\langle g_{t, k},\; m_{t, j} \rangle.
```

Notice the additive anchor $`\ell_{t-1}[a_{t, j}]`$! Anchoring on the lagged base log-prob ensures exact prior calibration over $`\mathcal{A}_t`$ (and naturally includes the exact tail log-mass $`L_{\text{tail}, t-1} = \log(1 - e^{L_{\text{in}, t-1}})`$ as a 33rd unperturbed tail slot!).
3. Read out the exact normalized backward log-likelihood of the *observed* token $`x_t`$ (at index $`j^*(x_t) \in \{1, \dots, 32\}`$) for each candidate $`k`$:

```math
\ell^{\text{ret}}_{t, k} = r_{t, k, j^*(x_t)} - \mathrm{logsumexp}\!\bigl(r_{t, k, 1}, \dots, r_{t, k, 32},\; L_{\text{tail}, t-1}\bigr).
```

### 3.4 Parity-Gated Log-Linear Fusion & Exact Partition Preservation
Form the normalized 2-step Bayes-parity log-distribution over $`\mathcal{C}_t`$:

```math
\ell^{(\text{BP})}_{t, k} = \bigl(\ell^{\text{skip}}_{t, k} + \ell^{\text{ret}}_{t, k}\bigr) - \mathrm{logsumexp}_{k'=1}^{32}\bigl(\ell^{\text{skip}}_{t, k'} + \ell^{\text{ret}}_{t, k'}\bigr).
```

Measure the **forward-vs-backward parity divergence** $`D_{\text{KL}, t} = \mathrm{KL}\bigl(P^{(1)}_t \,\|\, P^{(\text{BP})}_t\bigr)`$ and compute a conservative bounded mixing weight $`\lambda_t = \lambda_{\max}\,\sigma\bigl(w_\lambda^\top [H_t, \text{margin}_t, D_{\text{KL}, t}] + b_\lambda\bigr) \cdot \text{valid1}_t`$ (initialized near $`0`$, $`\lambda_{\max} = 0.35`$):

```math
\tilde{u}_{t, k} = (1 - \lambda_t)\,\ell^{(1)}_{t, k} + \lambda_t\,\ell^{(\text{BP})}_{t, k}
```

```math
u^{\text{final}}_{t, k} = \tilde{u}_{t, k} - \mathrm{logsumexp}_{k'=1}^{32} \tilde{u}_{t, k'} + L_{\text{in}, t}.
```

Scattering $`u^{\text{final}}_{t, k}`$ back into $`\ell_t[\mathcal{C}_t]`$ preserves exact global normalization ($`\sum_v e^{\ell^{\text{final}}_t[v]} \equiv 1`$).

---

## 4. Calibration & Verification Protocol

1. **Auxiliary Objectives During Post-Hoc Calibration (`~0.35 PF` on `4,000` cached rows):**
   - Train `Skip-2` directly with cross-entropy on the actual 2-step target $`x_{t+1}`$ within $`\mathcal{C}_t`$ (using `h_{t-1}`).
   - Train `Retro-1` directly with cross-entropy on the actual observed token $`x_t`$ within $`\mathcal{A}_t \cup \{\text{tail}\}`$ given the true future token $`x_{t+1}`$ (strictly during calibration!).
   - Simultaneously train the conservative parity gate $`\lambda_t`$ on the final fused NLL (40/20/20/20 weighted, 4-fold CV).
2. **Strict Causality Check:** Because $`\mathcal{C}_t`$, $`h_{t-1}`$, $`\mathcal{A}_t = \mathcal{C}_{t-1}`$, and $`x_t`$ depend exclusively on positions $`\le t`$, mutating any token $`x_{> t}`$ produces `0.0` change in `CBPR` logits at position $`t`$.

---

## 5. Role in Deployment & Failure Modes

- **Role:** Treat `CBPR` as an **optional Stage-2 enhancement** evaluated *after* `EG-CLR` (Idea 06) and `DT-CLDA` (Idea 05).
- **Primary Risk:** Because `h_{t-1}` and `h_t` come from the same frozen backbone, `Skip-2` errors can correlate with `1-step` errors, narrowing the PoE diversity gain. **Mitigation:** Gate inclusion strictly on achieving `>= 0.4 mBPB` held-out gain over `EG-CLR` alone in 4-fold CV before spending the `~0.35 PF` budget in final packaging.
