# Manifold-Aware Subsystem Merging & Morphological Tail Shrinkage (`MASM-MTS`)

**Author:** Arthur Ostapenko (@ArthurOstapenko)  
**Category:** Post-Training Weight-Space Optimization — Checkpoint Fusion & Head Denoising  
**Compatibility:** Zero full retraining; zero additional inference parameters; **`0.00 PF` extra eval FLOPs** (`~0.08–0.12 PF` forward-only validation search)  
**Compute & Parameter Cost:** `+0` model parameters, `0.00 PF` training steps, `0.00 PF` eval overhead  
**Compliance:** Purely modifies exported static model weights before inference; preserves strict intra-document causality, batch independence, and stateless inference and exact model architecture

---

## 1. Problem Statement

Multi-epoch training on a fixed data cap (e.g., 1.50 epochs over 500,000 sequential rows) creates a pronounced **asymmetric memorization gradient across parameter groups**:
- Late checkpoints (`ck_100`, end of Epoch 1.5) have substantially stronger contextual representations in Attention, MoE experts, and output projections than `ck_075`, **but** their high-capacity sparse lookup tables (`lex_v6` hash embeddings, `Engram` tables) and low-frequency vocabulary rows in the untied LM head (`W_head`) have over-adapted to the repeated second-epoch prefix (`0..258k`).
- Simple global Euclidean checkpoint averaging (`W_merged = 0.8 * W(ck_100) + 0.2 * W(ck_075)`) already yields `~1.0–1.3 mBPB`, yet leaves significant free performance on the table for **three geometric reasons**:
  1. **Uniform scalar alpha across heterogeneous subsystems:** Using the same `0.80/0.20` weight for sparse hash tables, MoE experts, Attention matrices, `Clean-CLB` residual mixers, and the jointly trained n-gram gate forces a sub-optimal compromise—under-regularizing sparse hash tables while over-damping well-generalizing Attention/head weights. It also ignores additional already-saved trajectory points (`ck_100_raw`, `ck_050`).
  2. **Euclidean spectral contraction on orthogonal manifolds:** Matrices trained with spectral orthogonalization (`NorMuon` on 2D/3D Attention/MoE weights) and exact orthogonal residual mixers (`Clean-CLB` rational Cayley rotations) live on curved manifolds (the Stiefel manifold and $`SO(S)`$). Taking a naive Euclidean average $`\alpha U_1 + (1-\alpha) U_2`$ strictly shrinks singular values ($`\|\alpha U_1 + (1-\alpha) U_2\|_2 < 1`$), attenuating signal gain across 18 layers and misaligning residual stream phases.
  3. **Rare-token head drift:** In an untied FP32 LM head (`W_head = H_head + MorphEmbed(v) @ U_head^T`), infrequent subwords (especially agglutinative Basque and Galician morphological variants) receive few gradient updates and overfit to isolated Epoch-1/2 occurrences, drifting away from their high-signal subword character-n-gram representation (`MorphEmbed`).

---

## 2. Core Idea

**Manifold-Aware Subsystem Merging & Morphological Tail Shrinkage (`MASM-MTS`)** replaces naive global `80/20` Euclidean merging with three zero-eval-FLOP weight-space operations validated strictly on the once-seen holdout slice (`[265k..499k)`):

1. **Per-Subsystem Multi-Checkpoint Convex Optimization:** Partitions the checkpoint into 6 natural parameter groups—`(G1) Sparse Hash Tables (lex_v6, Engram)`, `(G2) Attention + Embeddings`, `(G3) 128E MoE Experts + Shared FFN`, `(G4) Clean-CLB Cayley Mixers & Residual Gates`, `(G5) Untied LM Head + MoS-Morph + Copy/Pointer`, and `(G6) Joint N-Gram Gate`—and optimizes per-group convex simplex weights over the available trajectory snapshots `{ck_100_ema, ck_100_raw, ck_075, ck_050}` (leaving discrete load-balancing `router_bias` untouched).
2. **Geometry-Preserving Manifold Merging:**
   - For **orthogonal residual mixers** (`Clean-CLB` Cayley parameters $`A \in \mathfrak{so}(S)`$), merge strictly in the **Lie algebra (skew-symmetric tangent space)** before mapping via the Cayley transform $`Q = (I - A)(I + A)^{-1}`$, preserving exact orthogonality $`Q^\top Q = I`$.
   - For **`NorMuon`-trained 2D/3D matrices** (Attention `Q/K/V/O`, Shared FFN, MoE `w_up/w_down`), apply **spectral/Frobenius norm-restored spherical interpolation (SLERP)** or a single post-merge norm-matching rescaling so the merged matrix matches the interpolated RMS/spectral scale of its parents instead of shrinking inward.
3. **Morphological Tail Deadband Shrinkage (`MTS`, Zero Eval FLOPs):** On the untied LM head `W_head` (and optionally `W_tok`), computes each vocabulary token $`v`$'s corpus token frequency $`n_v`$ from the allowed `[0, 500k)` prefix (pure CPU count, `0` FLOPs) and applies a contractive deadband shrinkage that nudges **only low-frequency tail rows** slightly toward their shared character-n-gram morphological reconstruction `(B m) U_head^T`, leaving frequent irregular stems untouched!

---

## 3. Exact Mathematical Formulation

### 3.1 Subsystem Partition & Multi-Snapshot Simplex Weights
Given saved checkpoints from the same training run $`\mathcal{T} = \{W^{(1)}, \dots, W^{(M)}\}`$ (e.g., $`M = 4`$: `ck_100` EMA/blend50, `ck_100_raw`, `ck_075`, `ck_050`), assign each parameter group $`g \in \{1, \dots, 6\}`$ a simplex weight vector $`\mathbf{w}_g \in \Delta^{M-1}`$ ($`\sum_{m=1}^{M} w_{g, m} = 1`$, $`w_{g, m} \ge 0`$).

- Typical prior initialization:
  - `G1 (lex_v6 / Engram)`: heavier earlier-cut damping, e.g. `(0.55, 0.05, 0.30, 0.10)` (curbs Epoch-2 hash memorization).
  - `G2–G5 (Attention, MoE, CLB, Head)`: concentrated late, e.g. `(0.75, 0.10, 0.15, 0.00)`.
  - `G6 (Joint ng_gate)`: stays tightly aligned with final calibrated statistics, `(0.85, 0.00, 0.15, 0.00)`.

Optimize the $`6 \times (M-1) \le 18`$ scalar weights via derivative-free coordinate / Powell search (15–25 forward-only evaluations on a fixed 512-row subset of once-seen `[265k..499k)` using leave-chunk-out tables, costing only `~0.08–0.12 PF` total!).

### 3.2 Geometry-Preserving Weight Interpolation
1. **Cayley Lie-Algebra Merging (`Clean-CLB`):** Because `Clean-CLB S=2` already parameterizes its orthogonal stream rotation through a skew-symmetric generator $`A`$ (or angle parameter $`\theta`$), linear interpolation on the raw generator parameters $`A_{\text{merged}} = \sum_m w_{g, m} A^{(m)}`$ automatically yields an exact geodesic in $`SO(2)`$! If merging post-Cayley matrices $`Q^{(m)} \in SO(S)`$, map to tangent space via $`A^{(m)} = (I - Q^{(m)})(I + Q^{(m)})^{-1}`$, average, and retract via $`Q_{\text{merged}} = (I - A_{\text{merged}})(I + A_{\text{merged}})^{-1}`$.
2. **Norm-Preserving Spherical / Spectral-Matched Merging (`NorMuon` 2D/3D Weights):**
   For any 2D matrix (or 3D expert slice $`W_e \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}`$), let $`\bar{W} = \sum_{m=1}^{M} w_{g, m} W^{(m)}`$ be the Euclidean blend, and define the target interpolated Frobenius norm:

```math
\nu_{\text{target}} = \sum_{m=1}^{M} w_{g, m} \|W^{(m)}\|_F.
```

Apply exact norm restoration (with a learnable group-level damping exponent $`\rho_g \in [0, 1]`$, where $`\rho_g = 0`$ is Euclidean and $`\rho_g = 1`$ is exact spherical norm preservation):

```math
W_{\text{merged}} = \bar{W} \cdot \left(\frac{\nu_{\text{target}}}{\|\bar{W}\|_F + 10^{-8}}\right)^{\rho_g}.
```

For 2-checkpoint merges (`ck_100` and `ck_075`), this matches exact matrix SLERP to second order while generalizing cleanly to $`M \ge 3`$ snapshots at zero SVD cost. (Optionally, for 2D Attention projections, a 1-step Newton-Schulz spectral-balance blend can be ablated against Frobenius restoration.)

### 3.3 Morphological Tail Deadband Shrinkage (`MTS`) on Frozen `W_head`
In a model with an untied LM head decomposed as $`W_{\text{head}}[v] = H_{\text{head}}[v] + m_v^\top U_{\text{head}}^\top`$, where $`H_{\text{head}}[v] \in \mathbb{R}^{512}`$ is the idiosyncratic per-token vector and $`m_v = \frac{1}{|\mathcal{N}(v)|}\sum_{g \in \mathcal{N}(v)} \mathrm{morph\_emb}[g] \in \mathbb{R}^{48}`$ is token $`v`$'s exact character 2/3/4-gram morphological representation:

1. Compute exact corpus token counts $`n_v`$ over the allowed `[0, 500k)` prefix (pure CPU pass).
2. Define each token's **low-frequency shrinkage weight** $`\lambda_v \in [0, \lambda_{\max}]`$:

```math
\lambda_v = \lambda_{\max} \cdot \frac{n_0}{n_v + n_0} \cdot \mathbb{1}[v > 1 \;\land\; |\mathcal{N}(v)| > 0]
```

where $`n_0 \in \{50, 150, 500\}`$ controls the frequency crossover (frequent tokens with $`n_v \gg n_0`$ have $`\lambda_v \approx 0`$ and remain untouched; rare Basque/Galician inflected tokens with $`n_v \in [1, 50]`$ receive smooth shrinkage).
3. Compute the excess idiosyncratic deviation norm $`r_v = \|H_{\text{head}}[v]\|_2`$ and apply **deadband shrinkage** with threshold $`c_0`$ (preserving genuine irregular stems whose deviation exceeds noise, shrinking small noisy Epoch-1.5 memorization residuals toward zero so the effective weight $`W_{\text{head}}[v]`$ relies cleanly on its shared morphological basis $`m_v^\top U_{\text{head}}^\top`$):

```math
H_{\text{head}}^{\text{clean}}[v] = \bigl(1 - \lambda_v\,\psi(r_v)\bigr)\,H_{\text{head}}[v], \qquad \psi(r_v) = \mathrm{clip}\!\left(\frac{r_v - c_0}{r_v + 10^{-6}},\; 0,\; 1\right)
```

(or simple frequency-weighted linear shrinkage $`\psi \equiv 1`$ — both have only 2 global scalars $`(\lambda_{\max}, n_0)`$ plus optional $`c_0`$, tuned on the 512-row validation slice!).

Because `H_head_clean` is written directly back into `head.weight` inside `model.safetensors`, **`MTS` adds literally ZERO parameters and ZERO FLOPs at inference time!**

---

## 4. Reference Python Routine (Offline Checkpoint Export)

```python
import torch

def manifold_merge_state_dicts(
    sds: list[dict[str, torch.Tensor]],
    group_weights: dict[str, list[float]],
    group_norm_restore: dict[str, float],
) -> dict[str, torch.Tensor]:
    """Per-subsystem norm-preserving merge over M checkpoints (excludes router_bias)."""
    def classify_key(k: str) -> str:
        if "lex_embs" in k or "engrams" in k:
            return "sparse_hash"
        if "clb" in k or "stream" in k or "mix_" in k or "unet" in k:
            return "clb_resid"
        if ".w_up" in k or ".w_down" in k or "shared" in k or "router" in k:
            return "moe_ffn"
        if "ng_g" in k:
            return "ngram_gate"
        if "head" in k or "mos_" in k or "ptr_" in k or "morph" in k:
            return "head_copy"
        return "attn_emb"

    out = {}
    for k, v0 in sds[0].items():
        if (not v0.is_floating_point()) or k.endswith("router_bias") or any(k not in sd for sd in sds):
            out[k] = v0.clone()
            continue
        grp = classify_key(k)
        ws = group_weights[grp]
        rho = group_norm_restore.get(grp, 0.0)
        acc = sum(w * sd[k].float() for w, sd in zip(ws, sds) if w > 0.0)
        if rho > 0.0 and v0.ndim >= 2:
            if v0.ndim == 3:
                # Per-expert Frobenius norm restoration for 3D MoE pools [E, d_out, d_in]
                tgt = sum(w * sd[k].float().flatten(1).norm(dim=1, keepdim=True) for w, sd in zip(ws, sds) if w > 0.0)
                cur = acc.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8)
                acc = acc * ((tgt / cur) ** rho).view(-1, 1, 1)
            else:
                tgt = sum(w * sd[k].float().norm() for w, sd in zip(ws, sds) if w > 0.0)
                cur = acc.norm().clamp_min(1e-8)
                acc = acc * ((tgt / cur) ** rho)
        out[k] = acc.to(v0.dtype)
    return out
```

---

## 5. Hard Constraints, Cost & Verification

| Dimension | Specification |
|---|---|
| **Added Parameters / Eval FLOPs** | **0 parameters**, **0 eval FLOPs** (exact same checkpoint graph and inference latency). |
| **Validation Search Cost** | `~0.08–0.12 PF` forward-only on a 512-row validation subset from once-seen `[265k..499k)`. |
| **Risk & Guard** | Over-tuning `18` group weights to a tiny validation slice. **Mitigation:** Restrict to 4–6 coarse groups, enforce simplex convexity ($`w_{g,m} \ge 0`$), verify improvement on a disjoint held-out fold of `[265k..499k)` before exporting `ck_100`. |
| **Expected Impact** | `−0.4 to −1.2 mBPB` over flat `0.8·ck_100 + 0.2·ck_075` Euclidean interpolation, completely free at inference. |
