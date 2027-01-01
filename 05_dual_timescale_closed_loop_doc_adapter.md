# Dual-Timescale Closed-Loop Document Adapter (`DT-CLDA`)

**Author:** Arthur Ostapenko (@ArthurOstapenko)  
**Category:** Post-Training Test-Time Sequence Adaptation — Closed-Loop Fast-Weight Readout  
**Compatibility:** Zero full retraining; attaches strictly on top of frozen backbone representations `(x_final, h_mid)` and observed past tokens `ids_{<t}`  
**Compute & Parameter Cost:** `~250K–350K` learnable parameters (`~0.35 PF` calibration FLOPs on cached features; `O(T)` chunkwise FP32 inference, `< 2%` eval latency)  
**Compliance:** Strictly intra-document causal, batch-independent (`B=1 == B>1`), zero persistent cross-forward state (fast weights allocated as zeros per `forward()` and hard-reset on `eos`), exact FP32 stability

---

## 1. Problem Statement

Corpus-level n-gram and phrase indexes excel at recovering multi-token strings seen during training, but they **cannot** adapt to information that appears for the first time inside a held-out evaluation document—such as a newly enacted law number, a 2026 Wikipedia biography subject, an unseen Basque/Catalan institutional acronym, or an author's local orthography and register.

Meanwhile, existing frozen-backbone readout caches and single-rate fast-weight adapters suffer from **four core weaknesses**:
1. **Open-loop error accumulation:** Standard neural delta readouts accumulate raw past transitions without subtracting their *own* prior correction, preventing true closed-loop online linear regression over the active document.
2. **Non-zero corpus bias (window drift):** Raw next-token target embeddings $`e_{x_t}`$ have a strong non-zero conditional mean given $`h_{t-1}`$ under the global corpus distribution. Feeding uncentered residuals into a fast-weight matrix causes the fast weights to waste capacity re-learning the static corpus average and drift monotonically over a 1,000-token rolling window.
3. **Single-timescale forgetting trade-off:** A fast decay rate ($`\lambda \approx 0.70`$) adapts quickly to a local parenthetical or quoted clause but immediately forgets the document's overarching topic/morphology; a slow decay rate ($`\lambda \approx 0.99`$) preserves document register but lags badly across local topic switches and gets corrupted by short noisy bursts.
4. **Blind application on unexcited prefixes:** On the first 10–30 tokens of a document—or on novel contexts outside the span of previously observed keys—fast-weight predictions extrapolate wildly unless gated by a formal local excitation certificate.

---

## 2. Core Idea

**Dual-Timescale Closed-Loop Document Adapter (`DT-CLDA`)** bolts a compact, strictly causal, closed-loop test-time adaptation module onto the frozen final hidden state $`h_t`$ (optionally augmented with a mid-backbone tap $`h_t^{(\text{mid})}`$ and frozen token embeddings $`W_{\text{tok}}[x_t]`$) that resolves all four weaknesses simultaneously:

1. **Zero-Mean Corpus-Baseline Centering:** A lightweight frozen-feature regressor $`\hat{f}_{\text{base}}(h_{t-1})`$ (trained with stop-grad MSE to match the corpus-average target representation $`\mathbb{E}[f_t \mid h_{t-1}]`$) strips the static corpus expectation from every incoming transition $`(h_{t-1} \to x_t)`$. The residual target $`r_t = f_t - \hat{f}_{\text{base}}(h_{t-1})`$ is **strictly zero-mean under the global corpus prior**, isolating pure document-specific surprise!
2. **Coupled Dual-Timescale Fast-Weight Memory (`Fast + Slow`):** Maintains two matrix fast weights $`(S_{f, t}, S_{s, t}) \in \mathbb{R}^{d_k \times d_v}`$ per head driven by the **shared closed-loop prediction error** $`e_t = r_t - (S_{f, t-1} + S_{s, t-1})^\top k_t`$:
   - $`S_f`$ has high learning rate $`B_f`$ and faster retention decay $`A_f`$ (absorbs transient quotes, lists, and local phrasing shifts).
   - $`S_s`$ has lower learning rate $`B_s`$ and slow retention decay $`A_s \to 1`$ (consolidates persistent document register, domain vocabulary, and morphological preferences).
   - Because both states share the same rank-1 error vector $`e_t`$, **their coupled update remains strictly Rank-1 Diagonal-Plus-Low-Rank (DPLR)**—collapsing to a single exact $`C \times C`$ unit-lower-triangular chunkwise parallel solve (`C = 64`) with **provable global Lyapunov contraction** under arbitrary rotating keys, and exhibiting **spontaneous recovery** of persistent document traits immediately after temporary topic detours!
3. **Closed-Form Local Excitation Certificate (`PE-Gate`):** Tracks a tiny causal key covariance Gram matrix $`G_t = \gamma G_{t-1} + k_t k_t^\top \in \mathbb{R}^{d_k \times d_k}`$ (`d_k = 16` or `24`) and computes the exact ridge-leverage excitation score $`\eta_t = q_t^\top (G_t + \lambda I)^{-1} q_t \in (0, 1)`$, enforcing mathematically safe abstention whenever $`q_t`$ lies outside the subspace excited by the document prefix so far.

---

## 3. Exact Mathematical Formulation

Let $`B`$ be batch size, $`T = 1000`$, $`d = 512`$, chunk size $`C = 64`$ ($`T_{\text{pad}} = 1024`$), `eos = 1`, `doc = (ids == eos).cumsum(-1)`. Use $`H = 4`$ heads with $`d_k = 24`$ and $`d_v = 48`$ (`total val dim = 192`; optionally a second smaller $`H_m = 2, d_k = 16, d_v = 24`$ channel aligned to `MoS-Morph`). All recurrence steps run in **strict FP32**.

### 3.1 Strictly Causal Transitions & Zero-Mean Target Centering
At sequence index $`t \in \{0, \dots, T-1\}`$, the latest causally observable ground-truth token transition is $`(h_{t-1} \to x_t)`$:

```math
\mathrm{doc\_reset}_t = \mathbb{1}[t = 0] \lor \mathbb{1}[\text{doc}_t \neq \text{doc}_{t-1}] \lor \mathbb{1}[x_{t-1} = \text{eos}] \lor \mathbb{1}[x_t = \text{eos}], \qquad \text{valid}_t = \neg\mathrm{doc\_reset}_t.
```

Given frozen normalized backbone state $`\tilde{h}_t = \mathrm{RMSNorm}(h_t)`$ and frozen normalized input embedding $`\tilde{e}_t = \mathrm{RMSNorm}(W_{\text{tok}}[x_t])`$ (plus optionally $`\tilde{h}_t^{(\text{mid})}`$):
1. **Observed Target Representation (aligned to frozen `W_head` / `W_tok`):**

```math
f_t = W_v\,\tilde{e}_t \in \mathbb{R}^{H \times d_v}.
```

2. **Corpus-Average Baseline Predictor (Zero-Mean Centering):**

```math
\hat{f}_{\text{base}, t} = W_{\text{base}}\,\mathrm{SiLU}(W_{b1}\,\tilde{h}_{t-1}) \in \mathbb{R}^{H \times d_v}
```

trained with an auxiliary stop-grad MSE loss $`\mathcal{L}_{\text{center}} = \lambda_c \| \mathrm{sg}(f_t) - \hat{f}_{\text{base}, t} \|_2^2`$ on valid positions so that the centered surprise target:

```math
r_t = f_t - \mathrm{sg}(\hat{f}_{\text{base}, t})
```

has zero mean under the corpus distribution.
3. **Unit-Normalized Queries & Write Keys:**

```math
q_{t, h} = \frac{(W_q \tilde{h}_t)_h}{\|(W_q \tilde{h}_t)_h\|_2 + 10^{-6}} \in \mathbb{S}^{d_k - 1}, \qquad k_{t, h} = \frac{(W_k \tilde{h}_{t-1})_h}{\|(W_k \tilde{h}_{t-1})_h\|_2 + 10^{-6}} \in \mathbb{S}^{d_k - 1}.
```

### 3.2 Coupled Dual-Timescale Closed-Loop Update (Provably Contractive Rank-1 DPLR)
For each head $`h \in \{1, \dots, H\}`$, maintain fast state $`S_{f, t, h}`$ and slow state $`S_{s, t, h} \in \mathbb{R}^{d_k \times d_v}`$, hard-reset to $`\mathbf{0}`$ whenever $`\mathrm{doc\_reset}_t = 1`$.

Let per-head retention rates satisfy $`0 < A_{f, h}(t) < A_{s, h} < 1`$ (with $`A_{f, h}(t)`$ optionally token-gated by surprise shock and $`A_{s, h}`$ near $`0.98\text{--}0.998`$), and fix the learning-rate ratio $`\gamma_h = B_{s, h} / B_{f, h} \in (0, 0.35]`$ with token-gated fast step size $`\beta_t = B_{f, h}\,\sigma(w_{\beta, h}^\top \tilde{h}_{t-1} + b_{\beta, h}) \cdot \text{valid}_t`$:

```math
e_{t, h} = r_{t, h} - \bigl(S_{f, t-1, h} + S_{s, t-1, h}\bigr)^\top k_{t, h}
```

```math
S_{f, t, h} = A_{f, h}(t)\,S_{f, t-1, h} + \beta_t\,k_{t, h}\,e_{t, h}^\top
```

```math
S_{s, t, h} = A_{s, h}\,S_{s, t-1, h} + (\gamma_h \beta_t)\,k_{t, h}\,e_{t, h}^\top.
```

**Exact Lyapunov Stability Guarantee:** Define the weighted norm $`V(S_f, S_s) = \gamma_h \|S_f\|_F^2 + \|S_s\|_F^2`$. Because both updates share the exact same error $`e_t`$ and satisfy $`B_s / B_f = \gamma_h`$, the closed-loop homogeneous transition matrix on $`( \sqrt{\gamma_h} S_f, S_s )`$ along direction $`k_t`$ is **strictly symmetric** for every unit vector $`k_t`$:

```math
M_t = \begin{bmatrix} A_f - \beta_t & -\sqrt{\gamma_h}\,\beta_t \\ -\sqrt{\gamma_h}\,\beta_t & A_s - \gamma_h \beta_t \end{bmatrix}.
```

Restricting $`\beta_t \in \bigl[0,\; \frac{2 A_{\min}}{1 + \gamma_h}\bigr)`$ (guaranteed by bounding $`B_{f, h} \le \frac{1.5 A_{f, \min}}{1 + \gamma_h}`$) ensures $`\|M_t\|_2 < 1`$ identically for all arbitrary key sequences $`\{k_t\}`$, guaranteeing **global BIBO contraction with zero explosion on $`T = 1000`$**!

### 3.3 Exact $`O(T)`$ Chunkwise Unit-Lower-Triangular Solve (`C = 64`)
Within each chunk of $`C = 64`$ tokens (split internally on `doc_reset` boundaries via segment IDs), the total state $`S_{\text{tot}, t} = S_{f, t} + S_{s, t}`$ satisfies a scalar-kernel Volterra equation along the chunk:

```math
\text{For } i > j \text{ in same segment: } \quad \kappa_{i, j} = \beta_j \bigl(\Pi_{f, i}/\Pi_{f, j} + \gamma_h\,\Pi_{s, i}/\Pi_{s, j}\bigr)
```

where $`\Pi_{f, i} = \prod_{m \le i} A_{f, m}`$ and $`\Pi_{s, i} = \prod_{m \le i} A_{s, m}`$ are cumulative segmented products. Forming the strictly lower-triangular $`C \times C`$ matrix:

```math
L_{i, j} = \mathbb{1}[i > j \land \text{seg}_i = \text{seg}_j]\,\kappa_{i, j}\,\langle k_i, k_j \rangle,
```

the exact closed-loop errors $`E \in \mathbb{R}^{C \times d_v}`$ for all 64 steps in the chunk satisfy a **single unit-lower-triangular linear system**:

```math
(I_C + L)\,E = R - \hat{R}_{\text{init}}
```

solved cleanly via `torch.linalg.solve_triangular(..., upper=False, unitriangular=True)` in strict FP32, followed by one rank-$`C`$ matmul updating $`(S_f, S_s)`$ across chunk boundaries!

### 3.4 Excitation Certificate (`PE-Gate`) & Logit-Space Residual Output
For each head, maintain the scalar-decayed $`d_k \times d_k`$ key Gram matrix $`G_{t, h} = A_{s, h} G_{t-1, h} + \text{valid}_t\,k_{t, h} k_{t, h}^\top`$ (updated chunkwise via `64`-step prefix sums; $`d_k = 24 \implies 576`$ floats/head) and compute the bounded leverage excitation score at chunk/step granularity:

```math
\eta_{t, h} = 1 - \frac{\lambda_{\text{pe}}}{\lambda_{\text{pe}} + q_{t, h}^\top G_{t, h} q_{t, h}} \in [0, 1), \qquad (\text{or exact } q_t^\top (G_t + \lambda I)^{-1} G_t q_t).
```

Read out fast and slow adaptations separately:

```math
y_{f, t, h} = S_{f, t, h}^\top q_{t, h}, \qquad y_{s, t, h} = S_{s, t, h}^\top q_{t, h}
```

and form the **excitation-gated readout delta** mapped cleanly into the frozen output head space (via a zero-initialized projection $`W_{\text{out}} \in \mathbb{R}^{d \times (2 H d_v)}`$ into the frozen `W_head` subspace, OR directly as a residual on the `Top-K` candidates / `MoS-Morph` latent):

```math
\Delta h_t = W_{\text{out}} \Bigl(\eta_t \odot \bigl[g_{f, t} \odot y_{f, t},\; g_{s, t} \odot y_{s, t}\bigr]\Bigr).
```

Because $`W_{\text{out}}`$ is initialized to exact zero, `DT-CLDA` starts at exact **0.00 mBPB perturbation** to the frozen backbone and strictly adds online document adaptation where $`\eta_t`$ certifies local persistence of excitation! Additionally, the cosine alignment $`\cos(y_{f, t}, y_{s, t})`$ and excitation score $`\eta_t`$ are exported as compact diagnostic scalars (`12` floats) to downstream memory/mixture gates.

---

## 4. Reference Calibration & Frozen-Backbone Integration

1. **Zero Backbone Retraining:** Extract and cache `(h_final, h_mid, p_base, ids)` once on `~4,000` once-seen training rows (`[265k..499k)`).
2. **Fast Logit Projection Without Full `[B, T, V]` Materialization During Calibration:** Because the frozen `W_head` is fixed, apply the adapted hidden delta $`\tilde{h}_t^{\text{adapt}} = h_t + \Delta h_t`$ through the frozen `W_head` (chunked over `B*T`, or restricted to the exact `Top-K` union with target $`y_t`$ via exact log-partition compensation during calibration, then evaluated cleanly in full FP32 `W_head(h_t + Delta_h)`!).
3. **Training Objective:** Jointly minimize metric-aligned NLL (`40/20/20/20`, masking `eos`) + centering MSE $`\mathcal{L}_{\text{center}}`$ (`weight = 0.1`) + strong AdamW weight decay (`1e-2`) over `~250K–350K` total parameters for `15–25` epochs with 4-fold cross-validation (`~0.35 PF` total!).

---

## 5. Hard Constraints, Budget & Failure Modes

| Dimension | Specification |
|---|---|
| **Causality & Batch Invariance** | Write at index $`t`$ uses strictly `(h_{t-1}, ids_t)` when `same_doc` and `ids_t != eos`; read at $`t`$ uses $`q_t(h_t)`$ against state containing transitions $`\le t`$. Hard zero-reset on `eos`. Exact `B=1 == B>1`. |
| **Stability Guarantee** | Strict symmetric Lyapunov contraction $`\lVert M_t \rVert_2 < 1`$ proven for all unit keys $`k_t`$; strict FP32 `solve_triangular`. |
| **Compute & Param Budget** | `~250K–350K` learnable params; `~0.35 PF` calibration FLOPs; `< 2%` eval wall-time overhead at $`T = 1000`$. |
| **Key Risk & Guard** | Timescale collapse ($`A_f \to A_s`$) reducing the dual-rate system to a single-rate memory. **Mitigation:** Parameterize $`A_f \in [0.50, 0.88]`$ and $`A_s \in [0.94, 0.998]`$ on strictly disjoint intervals via bounded sigmoids, and monitor fast-vs-slow norm ratio during calibration. |
