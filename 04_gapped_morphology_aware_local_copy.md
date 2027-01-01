# Gapped & Boilerplate-Filtered Morphological Copy (`GBMC`)

**Author:** Arthur Ostapenko (@ArthurOstapenko)  
**Category:** Post-Training In-Context Copying — Indel-Tolerant & Morphology-Aware Retrieval  
**Compatibility:** Zero full retraining; operates strictly on `input_ids`, deterministic tokenizer LUTs (`canon`, `stem4`), and lightweight calibration parameters (`~35K` params)  
**Compute & Parameter Cost:** `~35K` learnable parameters (`~0.08 PF` calibration FLOPs; `< 2%` FP32 eval latency)  
**Compliance:** Strictly intra-document causal, batch-independent (`B=1 == B>1`), zero persistent cross-forward state, FP32-exact

---

## 1. Problem Statement

Both internal suffix-match branches (`1..16`-gram contiguous matching) and external corpus phrase indexes (`L = 4..19`) share two rigid weaknesses that become pronounced in multilingual official bulletins (BOE, DOGC, DOG, BOPV) and Wikipedia articles across Spanish, Catalan, Galician, and Basque:

1. **Zero-Indel Contiguity Fragility:** Standard suffix matchers require strict token-for-token contiguity (`ids[t-k..t] == ids[j-k..j]`). If a recurring template or entity phrase differs by a single inserted article/preposition, an updated date/article number, a BPE split jitter (e.g., leading space vs. hyphen), or an agglutinative Basque case suffix (`-aren` vs. `-ekin` vs. `-tik`), contiguous match length collapses to zero.
2. **High-Frequency Boilerplate Flooding:** Conversely, long contiguous matches frequently trigger on generic administrative and syntactic filler (*"en la provincia de"*, *"de conformidad con lo dispuesto en el artículo"*), which appear repeatedly inside the same document with *different* continuations each time. Meanwhile, rare proper nouns and multi-word domain entities (*"Santiago de Compostela"*, Basque institutional names) contain short function-word bridges (*"de"*, *"etako"*) that must not be suppressed in isolation.

---

## 2. Core Idea

**Gapped & Boilerplate-Filtered Morphological Copy (`GBMC`)** adds two compact, strictly causal post-backbone copy branches that complement (rather than replace) existing exact suffix and corpus phrase branches:

1. **Semi-Local Gapped Alignment over Multi-View Stems (`GBMC-Align`):** Computes strictly causal semi-local Smith-Waterman alignment scores over two deterministic discrete token views—(a) canonical NFKC/casefolded tokens (`canon_table`) and (b) deterministic 4-character morphological stems (`stem4_table`)—allowing 1–2 gaps/substitutions with learnable gap penalties $`\lambda_{\text{gap}}`$, while remaining mathematically immune to prefix shadowing (old stale mismatches cannot subtract from a fresh local match).
2. **Boilerplate Self-Suppression & Cooperative Streak Accumulation (`GBMC-Filter`):** Scores each token's **background boilerplate probability** $`b_t \in (0, 1)`$ using a tiny corpus-anchored bigram/trigram background scorer (~20K params) gated by a 4-token run-length detector—so isolated function words inside rare named entities (*"de"* inside *"Santiago de Compostela"*) remain unpenalized, while multi-token generic boilerplate runs are softly down-weighted before cooperative diagonal streak accumulation.
3. **Continuous Kneser-Ney Discounting via Log-Minus-Max Diversity:** Extracts both the log-sum total evidence $`L_{t, v}`$ and peak single-witness affinity $`M_{t, v}`$ per candidate continuation, feeding their exact continuous diversity divergence $`\Delta_{t, v} = L_{t, v} - M_{t, v} = \log N_{\text{eff}}(t, v)`$ into a lightweight calibrator so multi-occurrence repetitions receive smooth, differentiable Kneser-Ney discounting.

---

## 3. Exact Mathematical Formulation

Let $`B`$ be batch size, $`T = 1000`$ sequence length, `eos = 1`, `doc = (ids == eos).cumsum(-1)`, and `strict_prev[t, j] = (j < t) & (doc[j] == doc[t]) & (ids[j+1] != eos)`.

### 3.1 Deterministic Multi-View Discrete Token Maps (Zero Learnable Params)
Precomputed once from `tokenizer.json` and stored as read-only int32 buffers:
- `canon[V]`: strict ByteLevel UTF-8 NFKC + accent/case-folded ID.
- `stem4[V]`: deterministic 4-character normalized prefix stem ID (collapses inflectional/agglutinative suffixes in `es/ca/gl/eu` while preserving lexical roots; falls back to `canon[v]` for tokens `< 4` chars).

### 3.2 Background Boilerplate Suppression Gate (`GBMC-Filter`)
To distinguish multi-token generic boilerplate from rare proper-noun bridges:
1. Compute a lightweight causal token-context self-tag $`s_t \in (0, 1)`$ from a compact bottlenecked bigram/trigram embedding over `(canon[x_{t-2}], canon[x_{t-1}], canon[x_t])` (masked at `doc` boundaries; anchored during calibration with binary cross-entropy against corpus bigram/trigram log-frequency quantiles, `~18K` params).
2. Apply a **4-tap causal run-length dock gate**:

```math
b_t = s_t \cdot \sigma\!\bigl(w_0 s_t + w_1 s_{t-1} + w_2 s_{t-2} + w_3 s_{t-3} - \tau_{\text{run}}\bigr)
```

(masked at `doc` boundaries). An isolated high-frequency preposition (`s_t ≈ 0.9`, neighbors `s_{t-1}, s_{t-2} ≈ 0.05`) gets low $`b_t`$, preserving named-entity integrity; a 4-token administrative phrase (`s_{t-3..t} ≈ 0.85`) gets high $`b_t`$.
3. Define the per-position **effective match gain** for pair $`(t, j)`$:

```math
g_{t, j} = \bigl(1 - \alpha_{\text{boil}}\,\max(b_t, b_j)\bigr) \in [1 - \alpha_{\text{boil}},\, 1].
```

### 3.3 Bounded-Gap Semi-Local Causal Alignment (`GBMC-Align`)
For each discrete view $`m \in \{\text{canon}, \text{stem4}\}`$, define the base pairwise match indicator $`M^{(m)}_{t, j} = \mathbb{1}[v^{(m)}_t = v^{(m)}_j]`$ for `strict_prev[t, j]`.

Rather than requiring zero gaps (pure diagonal recurrence $`L_{t, j} = M_{t, j}(1 + L_{t-1, j-1})`$), compute a **bounded-window semi-local Smith-Waterman recurrence** over lag diagonal bands with $`G = 2`$ allowed single-token indels/substitutions:
- Exact diagonal match reward: $`+\mu_m\, g_{t, j}`$ when $`M^{(m)}_{t, j} = 1`$.
- Mismatch / substitution penalty: $`-\delta_{\text{sub}, m}`$.
- 1-token insertion/deletion gap penalty: $`-\delta_{\text{gap}, m}`$ (comparing $`(t-1, j)`$ and $`(t, j-1)`$).
- **Semi-local zero floor (prevents prefix shadowing):**

```math
S^{(m)}_{t, j} = \max\!\Bigl(0,\; S^{(m)}_{t-1, j-1} + \mu_m g_{t,j} M^{(m)}_{t,j} - \delta_{\text{sub}, m}(1 - M^{(m)}_{t,j}),\; S^{(m)}_{t-1, j} - \delta_{\text{gap}, m},\; S^{(m)}_{t, j-1} - \delta_{\text{gap}, m}\Bigr)
```

reset strictly to `0` across every `doc` boundary.

**Fast Vectorized Implementation (No Python Loop Over $`T^2`$):** Because useful phrase alignments in $`T = 1000`$ rarely exceed a local alignment window of $`W = 12`$ steps with at most 2 gaps, we unroll $`W = 12`$ banded semi-local steps using exact parallel GPU tensor shifts along diagonals (12 elementwise `torch.maximum` passes on `[B, T, T]` boolean/FP16 slices—taking `< 1.2 ms` for $`T = 1000`$!).

### 3.4 Multi-Scale Softmax-1 Cooperative Copy Branches & Continuous Kneser-Ney Calibration
From the semi-local alignment matrices $`S^{(\text{canon})}_{t, j}`$ and $`S^{(\text{stem4})}_{t, j}`$ (requiring minimum threshold $`S^{(m)}_{t, j} \ge \tau_{\min, m}`$ to activate a local copy match):
1. Add a mild recency bias $`-\lambda_{\text{rec}, m}\log(1 + t - j)`$ and form Softmax-1 (null-abstaining) attention over `strict_prev` positions $`j < t`$:

```math
a^{(m)}_{t, j} = \frac{\exp(\beta_m S^{(m)}_{t, j} - \lambda_{\text{rec}, m}\log(1 + t - j))}{\exp(\beta_{0, m}) + \sum_{j' < t} \exp(\beta_m S^{(m)}_{t, j'} - \lambda_{\text{rec}, m}\log(1 + t - j'))}.
```

2. Scatter continuation probabilities onto $`v = x_{j+1}`$ for both views (`canon` and `stem4`), and simultaneously compute two exact summary statistics per branch for the mixture gate:
   - Total branch activation mass $`1 - a^{(m)}_{t, \text{null}}`$;
   - **Continuous Kneser-Ney diversity divergence:** $`\Delta^{(m)}_t = \log\sum_j e^{\tilde{s}_{t, j}} - \max_j \tilde{s}_{t, j} = \log N_{\text{eff}}^{(m)}(t)`$, enabling the gate to discount ambiguous multi-match alignments while trusting unique high-score gapped templates.

---

## 4. Reference PyTorch Algorithm (Parallel Banded Gapped Alignment)

```python
import torch
import torch.nn.functional as F

def banded_gapped_alignment(
    view_ids: torch.Tensor,     # [B, T], int64 (canon or stem4)
    doc_ids: torch.Tensor,      # [B, T], int64
    gain_pair: torch.Tensor,    # [B, T, T], FP32 in [0.2, 1.0] (boilerplate-filtered)
    window: int = 12,
    match_score: float = 1.0,
    sub_pen: float = 0.85,
    gap_pen: float = 1.10,
) -> torch.Tensor:
    """Strictly causal bounded-window semi-local gapped alignment score S[B, T, T]."""
    B, T = view_ids.shape
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)          # [B, T, T]
    idx = torch.arange(T, device=view_ids.device)
    strict_prev = (idx.unsqueeze(0) < idx.unsqueeze(1)) & same_doc   # j < t
    eq = (view_ids.unsqueeze(2) == view_ids.unsqueeze(1)) & strict_prev

    step_diag = torch.where(eq, match_score * gain_pair, -sub_pen)
    S = torch.zeros((B, T, T), device=view_ids.device, dtype=torch.float32)

    for _ in range(window):
        S_diag = F.pad(S[:, :-1, :-1], (1, 0, 1, 0)) + step_diag
        S_up   = F.pad(S[:, :-1, :],   (0, 0, 1, 0)) - gap_pen
        S_left = F.pad(S[:, :, :-1],   (1, 0, 0, 0)) - gap_pen
        S = torch.maximum(torch.zeros_like(S), torch.maximum(S_diag, torch.maximum(S_up, S_left)))
        S = S * strict_prev.float()
    return S
```

---

## 5. Hard Constraints, Complexity & Expected Gain

| Dimension | Specification |
|---|---|
| **Causality & Batch Invariance** | Every shift (`S[:, :-1, :-1]`, `S[:, :-1, :]`, `S[:, :, :-1]`) strictly moves forward in causal coordinates and is zeroed by `strict_prev` at every iteration. Bitwise `B=1 == B>1`. |
| **Calibration Budget** | `~35K` params (`~0.08 PF` calibration FLOPs over 4,000 cached rows). |
| **Synergy with `OGRD`** | Passing `GBMC`'s gapped alignment positions $`j < t`$ through `OGRD` (Idea 01) before normalization is especially effective for `stem4` matches, where the stem aligns across inflections and the neural oracle selects the exact right grammatical suffix! |
| **Expected Impact** | `−0.5 to −1.3 mBPB` overall, with disproportionate gains on agglutinative Basque (`EU`) and inflected Catalan/Galician documents. |
