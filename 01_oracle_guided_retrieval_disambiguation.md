# Oracle-Guided Retrieval Disambiguation (`OGRD`)

**Author:** Arthur Ostapenko (@ArthurOstapenko)  
**Category:** Post-Training Inference & Calibration — Retrieval / Copy Disambiguation  
**Compatibility:** Zero full retraining; drop-in over any frozen autoregressive LM with neural copy/suffix branches and/or external corpus phrase/n-gram indexes  
**Compute & Parameter Cost:** ~20K–30K learnable scalar/projection parameters (`~0.02–0.05 PF` calibration FLOPs; `< 1.5%` FP32 inference overhead)  
**Compliance:** Strictly intra-document causal, batch-independent (`B=1 == B>1`), zero persistent cross-forward state, exact FP32 probability normalization (`|logsumexp(lp)| < 1e-5`)

---

## 1. Problem Statement

Modern hybrid language models combine a parametric neural distribution $`P_{\text{base}}(v \mid h_t)`$ with multiple non-parametric retrieval and copying branches:
1. **In-context neural pointers and suffix-match branches** (e.g., attention-based copy heads, induction heads, and exact/canonical local suffix matchers) that gather historical positions $`j < t`$ inside the active sequence.
2. **External corpus suffix/phrase indexes** (e.g., single-occurrence long-suffix phrase retrieval over the training corpus) that return a set of $`n_t \ge 1`$ matched continuation tokens $`\mathcal{S}_t = \{v_1, \dots, v_{n_t}\}`$ for a matched prefix ending at position $`t`$.

Both families suffer from a pervasive structural flaw: **pre-verification normalization (blind candidate smearing)**.

- Inside an in-context suffix or pointer branch, candidate historical positions $`j \in \mathcal{D}_b(t)`$ are weighted solely by match length, recency, or key-query dot product—completely blind to whether the proposed continuation token $`v_j`$ is even plausible under the frozen neural head $`P_{\text{base}}(\cdot \mid h_t)`$ or valid under byte/BPE grammar constraints. When a prefix repeats 10 times across a document with different continuations, probability mass is smeared across all 10 occurrences, diluting the contextually valid continuation and causing the mixture router to either reject the branch or incur high cross-entropy.
- Inside an external single-occurrence phrase index, when a prefix of length $`L \in \{4, 5, 7, 11, 19\}`$ matches $`n_t \in [2, 128]`$ occurrences in the training corpus, standard implementations assign **uniform weight $`1 / n_t`$** to every matched continuation token $`v \in \mathcal{S}_t`$. This causes a double penalty:
  1. It allocates probability mass to out-of-language, ungrammatical, or BPE-incompatible continuations (e.g., Spanish continuations inside a Catalan or Galician document).
  2. When a sticky online HMM tracks whether the active document is following a corpus phrase, the observed hit likelihood `follow = hits / n_t` is artificially depressed by $`1 / n_t`$ on multi-hit prefixes, prematurely resetting the HMM state and breaking phrase lock-on.

---

## 2. Core Idea

**Oracle-Guided Retrieval Disambiguation (`OGRD`)** lifts every copy, suffix, and corpus-retrieval branch from a blind scorer over candidates into a **continuation-conditioned posterior selector**.

Instead of normalizing candidate weights using surface scores alone and mixing the resulting smeared distribution linearly with $`P_{\text{base}}`$, `OGRD` evaluates each candidate's continuation token $`v`$ against a strictly causal, entropy-centered **base-model oracle functional** *inside* the branch before normalization:

```math
\psi_t(v) = \log P_{\text{base}}(v \mid h_t) + H(P_{\text{base}}(\cdot \mid h_t)) + \log I_{\text{valid}}(v \mid x_{\le t})
```

where:
- $`H_t = -\sum_{v=1}^{V} P_{\text{base}}(v \mid h_t)\log P_{\text{base}}(v \mid h_t)`$ is the Shannon entropy of the base distribution at step $`t`$. Adding $`H_t`$ centers the oracle around zero expected surprise ($`\mathbb{E}_{v \sim P_{\text{base}}}[\log P_{\text{base}}(v) + H_t] = 0`$), keeping scores scale-invariant across deterministic tokens ($`H_t \approx 0.1`$) and ambiguous tokens ($`H_t \approx 6.0`$).
- $`I_{\text{valid}}(v \mid x_{\le t}) \in \{0, 1\}`$ (or soft penalty in $`(0, 1]`$) encodes deterministic byte-level UTF-8 state legality and certified BPE boundary compatibility.

This single shift produces three immediate mathematical benefits:
1. **Within-branch disambiguation:** Contextually implausible or grammar-violating candidates are exponentially suppressed *before* branch normalization, concentrating mass onto the valid continuation(s).
2. **Exact closed-form branch evidence ($`\log Z_b`$):** The log-normalizer of the oracle-tilted candidate scores is the exact **log marginal likelihood (Bayesian evidence)** that branch $`b`$'s candidates agree with the base LM—giving the downstream mixture gate a principled, variance-reduced reliability signal.
3. **Sharper online HMM tracking:** Feeding the oracle-disambiguated continuation probability into the online sticky phrase HMM prevents multi-hit dilution from killing genuine phrase continuations.

An optional second stage (**2-Hop Associative Continuation**) extends the same oracle principle to 2-step intra-document chains $`t \to j_1 \to j_2`$ in $`O(T^2 r)`$ time via low-rank key factorization.

---

## 3. Exact Mathematical Formulation

Let $`B`$ be batch size, $`T`$ sequence length (`T = 1000`), $`V`$ vocabulary size (`V = 16384`), and `eos` the document boundary token (`eos = 1`). Define `doc = (ids == eos).cumsum(-1)` so every intra-document mask enforces `doc[j] == doc[t]`.

### 3.1 Strictly Causal Base Oracle Functional
Given the frozen base model's FP32 normalized log-probabilities $`\ell_t \in \mathbb{R}^{V}`$ (with $`p_t = \exp(\ell_t)`$) and deterministic validity mask $`m_t \in \{0, 1\}^V`$ (UTF-8 DFA allowed set, optionally combined with certified BPE non-conflict penalty $`\rho_{\text{bpe}}(v) \in \{1/256, 1\}`$):

```math
H_t = -\sum_{v=1}^{V} p_t(v)\,\ell_t(v), \qquad \tilde{\ell}_t(v) = \ell_t(v) + H_t + \log \rho_{\text{bpe}}(v)
```

Invalid UTF-8 tokens receive $`\tilde{\ell}_t(v) = -\infty`$. Note that $`\tilde{\ell}_t`$ depends strictly on $`x_{\le t}`$ and $`h_t`$.

### 3.2 Part A — Disambiguating External Corpus Phrase Retrieval (`OGRD-Phrase`)
Suppose at position $`t`$, an external sorted suffix index returns $`n_t \ge 1`$ matched continuation instances $`c_1, \dots, c_{n_t} \in \{0, \dots, V-1\}`$ (with multiplicity preserved if an occurrence repeats in the corpus). Standard phrase lookup defines:

```math
P_{\text{phr}}^{\text{unif}}(v \mid x_{\le t}) = \frac{1}{n_t} \sum_{m=1}^{n_t} \mathbb{1}[c_m = v].
```

`OGRD-Phrase` introduces a depth-conditioned inverse-temperature $`\gamma_d = \mathrm{softplus}(\theta_d) \in [0, \gamma_{\max}]`$ (one scalar per match depth $`d \in \{1, \dots, D_{\text{lens}}\}`$, e.g. 5 scalars for `LENS = (4, 5, 7, 11, 19)`, plus an optional log-count scaling $`\eta_d \log(1 + n_t)`$) and computes oracle-reweighted candidate weights strictly over the $`n_t`$ returned hits:

```math
s_{t, m} = \gamma_{d_t}\,\tilde{\ell}_t(c_m), \qquad \alpha_{t, m} = \frac{\exp(s_{t, m})}{\sum_{m'=1}^{n_t} \exp(s_{t, m'}) + \epsilon_d}
```

where $`\epsilon_d = \exp(b_{\text{null}, d}) > 0`$ is a learnable **null-abstention mass** (softmax-1). If all $`n_t`$ candidates have highly negative oracle scores ($`\tilde{\ell}_t(c_m) \ll 0`$), mass automatically shifts to the null slot:

```math
p_{\text{null}, t} = \frac{\epsilon_d}{\sum_{m'=1}^{n_t} \exp(s_{t, m'}) + \epsilon_d}, \qquad P_{\text{phr}}^{\text{OGRD}}(v \mid x_{\le t}) = p_{\text{null}, t}\, p_t(v) + \sum_{m=1}^{n_t} \alpha_{t, m}\,\mathbb{1}[c_m = v].
```

For the causal sticky HMM tracker (which updates at $`t \to t+1`$ using the observed next token $`y_t = x_{t+1}`$ strictly for positions $`> t`$):

```math
\text{follow}^{\text{OGRD}}_t = \sum_{m=1}^{n_t} \alpha_{t, m}\,\mathbb{1}[c_m = x_{t+1}] + p_{\text{null}, t}\, p_t(x_{t+1}).
```

When $`n_t = 1`$ and $`\epsilon_d \to 0`$, `OGRD-Phrase` recovers exact single-occurrence phrase copying; when $`n_t > 1`$, it dynamically collapses ambiguous hits onto the contextually valid token(s) while preserving exact corpus multiplicity as the prior.

### 3.3 Part B — Disambiguating Internal In-Context Copy & Suffix Branches (`OGRD-Local`)
Let a frozen LM expose $`M`$ internal in-context copy/suffix branches (e.g., 3 direct copy heads, 1 induction head, and 6 suffix branches), where branch $`b \in \{1, \dots, M\}`$ produces prior position log-scores $`u_{b, t, j}`$ (or probabilities $`\pi_{b, t, j} > 0`$, converted via $`u_{b, t, j} = \log(\pi_{b, t, j} + 10^{-30})`$) over strictly causal positions $`j \in \mathcal{D}_b(t)`$, with associated candidate token $`v_{b, j} = x_j`$ (direct copy, $`j \le t`$) or $`v_{b, j} = x_{j+1}`$ (induction/suffix, $`j < t`$).

With learnable branch inverse-temperature $`\gamma_b \ge 0`$ and null-abstention bias $`\beta_b \in \mathbb{R}`$:

```math
\tilde{u}_{b, t, j} = u_{b, t, j} + \gamma_b\,\tilde{\ell}_t(v_{b, j}), \qquad \log Z_{b, t} = \mathrm{logsumexp}_{j \in \mathcal{D}_b(t)} \tilde{u}_{b, t, j}
```

```math
w_{b, t, j} = \frac{\exp(\tilde{u}_{b, t, j})}{\exp(\log Z_{b, t}) + \exp(\beta_b)}, \qquad w_{b, t}^{\text{null}} = \frac{\exp(\beta_b)}{\exp(\log Z_{b, t}) + \exp(\beta_b)}.
```

Two compact scalar statistics per branch are extracted for the downstream mixture gate:
1. **Normalized branch log-evidence:** $`e_{b, t} = \log Z_{b, t} - \mathrm{logsumexp}_{j \in \mathcal{D}_b(t)} u_{b, t, j}`$ (exact log Bayesian marginal likelihood ratio of branch $`b`$ against the base oracle).
2. **Post-disambiguation peak concentration:** $`c_{b, t} = \max_{j \in \mathcal{D}_b(t)} w_{b, t, j}`$.

A lightweight post-hoc calibration gate adjusts the branch mixture log-weights using $`(e_{b, t}, c_{b, t}, H_t, \text{margin}_t)`$ initialized at exact zero residual (identity with the frozen model at step 0).

### 3.4 Part C — Optional 2-Hop Associative Continuation (`OGRD-2Hop`)
Standard induction heads only match 1-hop pairs ($`x_j \approx x_t \Rightarrow x_{j+1}`$). When a document links entity $`A \to B`$ in paragraph 1 and $`B \to C`$ in paragraph 2, predicting $`C`$ from $`A`$ requires a 2-hop chain $`t \to j_1 \to j_2`$.

Using frozen normalized hidden states $`\tilde{h}_t = \mathrm{RMSNorm}(h_t)`$ and a low-rank strictly positive feature map $`\phi(z) = \mathrm{ELU}(W_{\phi} z) + 1 \in \mathbb{R}_+^r`$ ($`r = 32`$):
1. Compute intra-document 1-hop transition affinity $`A_{t, j_1} = \langle \phi_q(\tilde{h}_t), \phi_k(\tilde{h}_{j_1}) \rangle`$ for $`j_1 < t`$.
2. Accumulate strictly causal intermediate continuation mass via a single $`O(T r)`$ segmented prefix sum over positions $`j_2 < t`$:

```math
S_{t, v} = \sum_{j_2 < t,\; \text{doc}_{j_2}=\text{doc}_t} \mathbb{1}[x_{j_2+1}=v]\,\phi_k(\tilde{h}_{j_2}) \quad \text{(stored sparsely over active document tokens)}.
```

3. Compute the 2-hop associative score in $`O(T^2 r)`$ (zero $`O(T^3)`$ tensor!) and pass the resulting candidate positions through the same `OGRD` oracle functional $`\tilde{\ell}_t(x_{j_2+1})`$ before adding it as an extra branch to the mixture router.

---

## 4. Reference PyTorch Algorithm

```python
import torch
import torch.nn.functional as F

def ogrd_disambiguate_phrase_hits(
    base_logprobs: torch.Tensor,     # [B, T, V], FP32 normalized
    dfa_allowed: torch.Tensor,       # [B, T, V], bool
    bpe_invalid: torch.Tensor,       # [B, T, V], bool
    where: torch.Tensor,             # [N_hits], flat index in [0, B*T)
    cand_ids: torch.Tensor,          # [N_hits], token id in [0, V)
    depth_flat: torch.Tensor,        # [B*T], int in [0, D]
    gamma_by_depth: torch.Tensor,    # [D+1], >= 0
    null_bias_by_depth: torch.Tensor,# [D+1], float
    bpe_log_pen: float = -5.545177,  # log(1/256)
):
    """Returns disambiguated per-hit weights alpha [N_hits] and per-pos null mass [B*T]."""
    B, T, V = base_logprobs.shape
    lp = base_logprobs.float()
    p = lp.exp()
    ent = -(p * lp).sum(dim=-1)  # [B, T]

    # Oracle functional on every hit (gather only N_hits scalars — zero [B,T,V] copy!)
    lp_flat = lp.view(B * T, V)
    ent_flat = ent.view(B * T)
    ok_dfa = dfa_allowed.view(B * T, V)[where, cand_ids]
    bad_bpe = bpe_invalid.view(B * T, V)[where, cand_ids]

    oracle = lp_flat[where, cand_ids] + ent_flat[where]
    oracle = oracle + torch.where(bad_bpe, bpe_log_pen, 0.0)
    oracle = torch.where(ok_dfa, oracle, torch.full_like(oracle, -1e4))

    g = gamma_by_depth[depth_flat[where]]
    s = (g * oracle).clamp(-30.0, 30.0)

    # Numerically stable segmented softmax-1 over ragged hits per flat position
    pos_max = torch.full((B * T,), -1e9, device=lp.device, dtype=torch.float32)
    pos_max.scatter_reduce_(0, where, s, reduce="amax", include_self=True)
    null_b = null_bias_by_depth[depth_flat]
    m_all = torch.maximum(pos_max, null_b)

    exp_s = torch.exp(s - m_all[where])
    denom = torch.exp(null_b - m_all).clone()
    denom.scatter_add_(0, where, exp_s)

    alpha = exp_s / denom[where].clamp_min(1e-30)
    p_null = torch.exp(null_b - m_all) / denom.clamp_min(1e-30)
    return alpha, p_null
```

---

## 5. Hard Constraints, Complexity & Calibration Protocol

| Requirement | Guarantee |
|---|---|
| **Intra-document causality** | `oracle` at position $`t`$ depends strictly on $`h_t`$, $`x_{\le t}`$; HMM updates at $`t \to t+1`$ shift right by 1 and reset on `eos`. |
| **Batch independence (`B=1 == B>1`)** | Strictly per-sequence operations (`scatter_reduce_` indexed by local flat position `b*T + t`, zero cross-sequence reductions). |
| **Zero persistent cross-forward state** | Stateless parameters only (`gamma_d`, `null_bias_d`, tiny gate MLP). |
| **Parameter & FLOP budget** | `OGRD-Phrase`: `< 50` scalars (`~0.005 PF`); `OGRD-Local`: `~20K` params (`~0.02 PF`); `OGRD-2Hop`: `~35K` params (`~0.04 PF`). |
| **Calibration safety** | Calibrate strictly on held-out/once-seen training rows using leave-chunk-out corpus tables so `br_index` has zero self-hits during fitting; enforce `gamma_d <= 2.0` to prevent over-sharpening onto base-model errors. |

---

## 6. Failure Modes & Ablation Protocol

- **Over-sharpening (`gamma` too large):** If $`\gamma_b \gg 1`$, the retrieval branch collapses onto $`P_{\text{base}}`$'s top-1 prediction even when the corpus phrase actually holds a rare proper noun that $`P_{\text{base}}`$ underestimates. **Mitigation:** Cap $`\gamma_d \in [0, 1.5]`$ via `1.5 * sigmoid(theta_d)` and retain the learnable null-abstention bias $`\beta_b`$.
- **Ablation Ladder:**
  1. Baseline frozen model + unmodified phrase index (`1/n` uniform).
  2. `+ OGRD-Phrase` only (10–20 scalars; verify HMM `follow` hit-rate rises on multi-hit prefixes and BPB drops on all 4 languages).
  3. `+ OGRD-Local` on internal pointer + suffix branches (`~20K` params).
  4. `+ OGRD-2Hop` associative branch (keep only if held-out gain exceeds `0.3 mBPB`).
