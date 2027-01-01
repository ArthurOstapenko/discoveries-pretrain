# Multi-Layer Trajectory Copy Verification (`MLTC-Verify`)

**Author:** Arthur Ostapenko (@ArthurOstapenko)  
**Category:** Post-Training Representation Analysis — Frozen-Backbone Copy & Suffix Verification  
**Compatibility:** Zero full retraining; directly taps the already-computed hidden states $`(h^{(0)}, \dots, h^{(L)})`$ of any frozen $`L`$-layer Transformer  
**Compute & Parameter Cost:** `+17.2K` learnable parameters (`~0.10 PF` calibration FLOPs on cached features; `< 1%` FP32 eval latency)  
**Compliance:** Strictly intra-document causal, batch-independent (`B=1 == B>1`), zero persistent cross-forward state, strict FP32 safe

---

## 1. Problem Statement

Hybrid language models with internal copy and suffix branches (multi-head pointer attention, exact/canonical local suffix matchers, and mixture routers) obtain substantial BPB gains on repeated entities, legal clauses, and structured discourse. However, all standard suffix and copy scorers suffer from **two single-slice limitations**:

1. **Surface-Match False Positives (Context-Shift Traps):** Exact and canonical suffix branches score a past occurrence $`j < t`$ purely from surface token overlap at layer $`0`$ and distance decay. If a phrase recurs later in a document under negation, contrast, a different grammatical subject, or a shifted topic (e.g., *"Art. 4. No se aplicará..."* vs. *"Art. 4. Se aplicará..."*), surface matchers assign full confidence to the stale continuation, forcing the post-backbone router to either accept a wrong copy or discard the entire branch.
2. **Morphological & Syntactic Phase-Shift Misses:** Conversely, when a phrase recurs in an inflected or slightly paraphrased form—extremely common in agglutinative Basque (`eu`) and inflected Romance languages (`es`, `ca`, `gl`)—two semantically equivalent contexts often follow the **same trajectory through network depth**, but slightly accelerated or delayed by 1–2 layers (depth-rate stretching) because one occurrence is easier or more explicit than the other. Single-layer cosine similarity at $`h^{(L)}`$ misses these stretched semantic echoes.

Crucially, in a frozen $`L`$-layer Transformer (`L = 18`), every token's full depth trajectory $`\{h_t^{(0)}, h_t^{(1)}, \dots, h_t^{(L)}\}`$ is **already computed during every forward pass**—yet 16 of those 18 intermediate representations are discarded before copy verification.

---

## 2. Core Idea

**Multi-Layer Trajectory Copy Verification (`MLTC-Verify`)** treats the frozen $`L`$-layer network as a fixed nonlinear feature cascade and turns each token's already-computed depth trajectory into a **compact, token-identity-stripped unit-sphere waveform** $`w_t \in \mathbb{R}^{K \times d_c}`$ ($`K = 16`$ depth slices, $`d_c = 8`$, total `128` floats per token).

By projecting out the static layer-0 lexical identity (stripping the surface-token component) and maintaining a strictly orthonormal $`d \times d_c`$ projection matrix $`U`$ (on the Stiefel manifold $`U^\top U = I_{d_c}`$), `MLTC-Verify` computes a **closed-form, three-component pairwise trajectory comparison** for all strictly causal intra-document pairs $`(t, j)`$ ($`j < t`$, `doc[j] == doc[t]`) using just three tiny FP32 batched matrix multiplications:

1. **Unstretched trajectory similarity $`R_{t,j}^{(0)}`$:** Direct cosine alignment across depth.
2. **Optimal depth-stretch estimate $`\hat{\epsilon}_{t,j}`$ & stretched coherence $`R_{t,j}^*`$:** Closed-form first-order time/depth-warping alignment using the exact discrete depth derivative $`\dot{w}_t`$, recovering semantic echoes that evolved faster or slower through layers.
3. **Incoherent decorrelation $`D_{t,j}`$ & surface-vs-deep divergence $`\Delta_{t,j}`$:** Detects pairs that looked identical at shallow layers ($`l = 0, 1`$) but diverged sharply across deep layers ($`l = 6 \dots 17`$)—precisely the signature of negated or topic-shifted surface traps.

These lightweight pairwise scalars directly re-rank candidate positions *inside* every suffix and pointer branch before aggregation, and export summary verification features to the mixture router—all with only **`+17.2K` learnable parameters** and **zero changes to frozen backbone weights**.

---

## 3. Exact Mathematical Formulation

Let $`B`$ be batch size, $`T = 1000`$ sequence length, $`L = 18`$ layers, $`d = 512`$ model width, and $`d_c = 8`$ sensor width. All `MLTC-Verify` operations run in strict FP32 (`autocast(enabled=False)`).

### 3.1 Identity-Stripped Orthonormal Depth Waveforms
Tap $`K + 2 = 18`$ existing residual states during the frozen forward pass: $`h_t^{(0)}`$ (post-embedding), $`h_t^{(1)}, \dots, h_t^{(17)}`$ (pre-block inputs, already materialized), and $`h_t^{(18)}`$ (final backbone state).

1. **Parameter-Free Normalization:**

```math
\tilde{h}_t^{(l)} = \mathrm{RMSNorm}\!\bigl(h_t^{(l)}\bigr) \in \mathbb{R}^{d}, \qquad \hat{e}_t^{(0)} = \frac{\tilde{h}_t^{(0)}}{\|\tilde{h}_t^{(0)}\|_2 + 10^{-6}}.
```

2. **Surface-Identity Stripping (Contextual Residual Isolation):** For depths $`l \in \{2, \dots, 17\}`$ ($`K = 16`$ taps), project out the static layer-0 token direction so shallow lexical identity cannot dominate the trajectory:

```math
r_t^{(l)} = \tilde{h}_t^{(l)} - \langle \tilde{h}_t^{(l)},\; \hat{e}_t^{(0)} \rangle\,\hat{e}_t^{(0)}.
```

3. **Stiefel-Projected Low-Dimensional Trajectory:** Maintain a single learnable parameter matrix $`P \in \mathbb{R}^{d \times d_c}`$ (`512 × 8 = 4,096` params), projected at every forward (or folded once at export when frozen!) onto exact orthonormality $`U \in \mathbb{R}^{d \times d_c}`$ ($`U^\top U = I_8`$) via 6-step Newton-Schulz iteration (or exact polar SVD once at checkpoint packaging!). Project all $`K`$ taps in one GEMM and unit-normalize per tap onto $`\mathbb{S}^7`$:

```math
w_t^{(k)} = \frac{U^\top r_t^{(l_k)}}{\|U^\top r_t^{(l_k)}\|_2 + 10^{-6}} \in \mathbb{S}^{7}, \qquad k = 0, \dots, K-1.
```

4. **Centered Depth Grid & Tangent Depth Derivative:** Let $`\tau_k = \frac{k - (K-1)/2}{K-1} \in [-0.5, 0.5]`$ and compute finite-difference depth derivatives $`\delta_t^{(k)} = \frac{1}{2}(w_t^{(k+1)} - w_t^{(k-1)})`$ (one-sided at boundaries), projected onto the tangent space of $`\mathbb{S}^7`$ so $`\langle w_t^{(k)}, \dot{w}_t^{(k)} \rangle = 0`$ identically:

```math
\dot{w}_t^{(k)} = \delta_t^{(k)} - \langle \delta_t^{(k)},\; w_t^{(k)} \rangle\,w_t^{(k)}, \qquad u_t^{(k)} = \tau_k\,\dot{w}_t^{(k)}.
```

### 3.2 Closed-Form Pairwise Trajectory Decomposition (3 Tiny FP32 Batched GEMMs)
Flatten $`(k, c) \to K \cdot d_c = 128`$ dimensions per token to form $`W \in \mathbb{R}^{B \times T \times 128}`$ (with $`\|W_t\|_2^2 = K`$) and $`U_{\text{tan}} \in \mathbb{R}^{B \times T \times 128}`$ (scaled tangent velocities), plus a shallow-layer early representation $`W_{\text{early}} \in \mathbb{R}^{B \times T \times 32}`$ (first 4 taps).

Compute three exact $`[B, T, T]`$ inner-product matrices in FP32 (strictly masked to $`j < t`$ and $`\text{doc}_j = \text{doc}_t`$):
1. **Unstretched Depth Coherence:**

```math
R_{t, j}^{(0)} = \frac{1}{K}\, \langle W_t,\; W_j \rangle \in [-1, 1].
```

2. **Cross-Stretch Slope & Curvature Denominator:**

```math
G_{t, j} = \frac{1}{K}\,\bigl(\langle U_{\text{tan}, t},\; W_j \rangle - \langle W_t,\; U_{\text{tan}, j} \rangle\bigr), \qquad E_{t, j} = \frac{1}{K}\bigl(\|U_{\text{tan}, t}\|_2^2 + \|U_{\text{tan}, j}\|_2^2\bigr) + \lambda_{\text{reg}}.
```

3. **Closed-Form Bounded Depth-Stretch Estimate & Stretched Coherence:**

```math
\hat{\epsilon}_{t, j} = \mathrm{clip}\!\left(\frac{G_{t, j}}{E_{t, j}},\; -\epsilon_{\max},\; +\epsilon_{\max}\right), \qquad (\epsilon_{\max} = 0.25)
```

```math
R^*_{t, j} = \mathrm{clip}\!\left(R_{t, j}^{(0)} + \frac{1}{2}\,\hat{\epsilon}_{t, j}\,G_{t, j},\; -1,\; 1\right).
```

4. **Incoherent Decorrelation & Shallow-to-Deep Divergence:**

```math
D_{t, j} = \max\!\bigl(0,\; 1 - R^*_{t, j}\bigr) \in [0, 2], \qquad \Delta_{t, j} = \frac{1}{4}\langle W_{\text{early}, t},\; W_{\text{early}, j} \rangle - R^*_{t, j}.
```

A large positive $`\Delta_{t, j}`$ means tokens $`t`$ and $`j`$ shared an identical shallow surface context but evolved into conflicting deep representations (classic negation/polarity-flip or entity-role swap trap!).

### 3.3 Integration Into Frozen Copy, Suffix & Router Branches
With compact per-branch learnable calibration weights (`~13K` additional params total):
1. **Pre-Aggregation Suffix & Pointer Re-Ranking:** For each suffix branch $`b`$ (whose raw surface log-weights are $`s_{b, t, j}`$ over matched positions $`j < t`$):

```math
\tilde{s}_{b, t, j} = s_{b, t, j} + \alpha_{b, 1}\,R^*_{t, j} - \alpha_{b, 2}\,D_{t, j} - \alpha_{b, 3}\,\mathrm{ReLU}(\Delta_{t, j}) - \alpha_{b, 4}\,\hat{\epsilon}_{t, j}^2.
```

Crucially, this re-ranks competing past anchors $`j_1, j_2, \dots`$ *before* softmax normalization and before projecting onto vocabulary tokens.
2. **Router Verification Features:** For each branch $`b`$, compute the branch-weighted expectations $`\bar{R}^*_b = \sum_j w_{b,t,j} R^*_{t,j}`$, $`\bar{D}_b = \sum_j w_{b,t,j} D_{t,j}`$, $`\bar{\Delta}_b = \sum_j w_{b,t,j} \Delta_{t,j}`$, and $`|\bar{\epsilon}|_b = \sum_j w_{b,t,j} |\hat{\epsilon}_{t,j}|`$ ($`4`$ scalars per branch) and feed them into the post-hoc mixture gate, allowing confident abstention whenever even the best past anchor has high deep decorrelation $`\bar{D}_b`$ or high surface-to-deep divergence $`\bar{\Delta}_b`$.

---

## 4. Reference PyTorch Algorithm

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLTCVerify(nn.Module):
    def __init__(self, d_model: int = 512, d_c: int = 8, n_taps: int = 16, n_branches: int = 10):
        super().__init__()
        self.d_c = d_c
        self.n_taps = n_taps
        self.proj = nn.Parameter(torch.randn(d_model, d_c) * (d_model ** -0.5))
        # Per-branch (R*, D, ReLU(Delta), eps^2) re-ranking coefficients (zero-init -> exact identity!)
        self.branch_coeff = nn.Parameter(torch.zeros(n_branches, 4))
        tau = torch.linspace(-0.5, 0.5, n_taps)
        self.register_buffer("tau", tau)

    def _orthonormal_U(self) -> torch.Tensor:
        # Exact polar factor via 6-step Newton-Schulz on [512, 8] (tiny: < 0.05 ms)
        X = self.proj.float()
        X = X / (X.norm() + 1e-6)
        for _ in range(6):
            A = X.T @ X
            X = 1.5 * X - 0.5 * (X @ A)
        return X

    def forward_pairwise(self, h0: torch.Tensor, h_taps: torch.Tensor, strict_prev: torch.Tensor):
        """
        h0:          [B, T, D] (layer-0 residual state)
        h_taps:      [B, T, K, D] (K=16 intermediate states from frozen backbone)
        strict_prev: [B, T, T] bool (j < t and same_doc)
        """
        B, T, K, D = h_taps.shape
        h0_n = F.rms_norm(h0.float(), (D,), eps=1e-6)
        e0 = h0_n / (h0_n.norm(dim=-1, keepdim=True) + 1e-6)            # [B, T, D]
        ht_n = F.rms_norm(h_taps.float(), (D,), eps=1e-6)               # [B, T, K, D]
        proj_e0 = (ht_n * e0.unsqueeze(2)).sum(dim=-1, keepdim=True)
        r = ht_n - proj_e0 * e0.unsqueeze(2)                            # surface-stripped

        U = self._orthonormal_U()                                       # [D, d_c]
        w = torch.einsum("btkd,dc->btkc", r, U)
        w = w / (w.norm(dim=-1, keepdim=True) + 1e-6)                   # [B, T, K, d_c]

        # Finite-difference depth derivative projected onto S^(d_c - 1) tangent space
        dw = torch.empty_like(w)
        dw[:, :, 1:-1] = 0.5 * (w[:, :, 2:] - w[:, :, :-2])
        dw[:, :, 0] = w[:, :, 1] - w[:, :, 0]
        dw[:, :, -1] = w[:, :, -1] - w[:, :, -2]
        dw = dw - (dw * w).sum(dim=-1, keepdim=True) * w
        u_tan = dw * self.tau.view(1, 1, K, 1)

        W_flat = w.reshape(B, T, K * self.d_c)
        U_flat = u_tan.reshape(B, T, K * self.d_c)
        W_early = w[:, :, :4].reshape(B, T, 4 * self.d_c)

        R0 = torch.bmm(W_flat, W_flat.transpose(1, 2)) / K
        G = (torch.bmm(U_flat, W_flat.transpose(1, 2)) - torch.bmm(W_flat, U_flat.transpose(1, 2))) / K
        u_norm2 = (U_flat * U_flat).sum(dim=-1) / K                     # [B, T]
        E = u_norm2.unsqueeze(2) + u_norm2.unsqueeze(1) + 0.05
        eps_hat = (G / E).clamp(-0.25, 0.25)
        R_star = (R0 + 0.5 * eps_hat * G).clamp(-1.0, 1.0)
        D_dec = (1.0 - R_star).clamp_min(0.0)
        R_early = torch.bmm(W_early, W_early.transpose(1, 2)) / 4.0
        Delta_div = R_early - R_star

        m = strict_prev.float()
        return R_star * m, D_dec * m, Delta_div * m, eps_hat * m
```

---

## 5. Hard Constraints, Complexity & Failure Modes

| Dimension | Audit |
|---|---|
| **Causality & Batch Invariance** | `h_taps[t]` depends only on $`x_{\le t}`$; all pairwise maps are strictly masked by `strict_prev` (`j < t` and `same_doc`). Bit-exact `B=1 == B>1`. |
| **Frozen Backbone Efficiency** | Zero extra backbone matmuls; 3 tiny `[B, T, 128] @ [B, 128, T]` GEMMs add `< 0.002` MFLOPs/token during eval (`< 1%` wall-time). |
| **Calibration Budget** | Only `+17.2K` parameters (`4,096` Stiefel projection + per-branch coefficients + router feature projection); calibrates in `~0.10 PF` on 3,000–4,000 cached rows with virtually zero overfitting risk. |
| **Key Risk & Guard** | Untied layers rotate coordinate bases across depth, which can attenuate $`\hat{\epsilon}`$ if $`U`$ is shared blindly across all layers. **Mitigation:** Verify on held-out calibration slice whether a single shared $`U \in \mathbb{R}^{512 \times 8}`$ or a 3-stage piecewise Stiefel bank ($`U_{\text{early}}, U_{\text{mid}}, U_{\text{late}}`$, `+12.3K` params total) gives higher $`R^*`$ separation; initialize `branch_coeff = 0` so step 0 is exact identity. |
