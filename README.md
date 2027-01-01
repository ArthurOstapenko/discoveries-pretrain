# Language Model Pretraining & Post-Training Discoveries

A collection of self-contained architectural, probabilistic, and weight-space methods for improving autoregressive language models under strict compute, data, causality, and FP32 evaluation constraints.

## Index

| # | Method | Acronym | Focus Area | Document | OpenTimestamps Proof |
|---:|---|---|---|---|---|
| 01 | Oracle-Guided Retrieval Disambiguation | `OGRD` | Post-training retrieval & copy disambiguation | [01_oracle_guided_retrieval_disambiguation.md](01_oracle_guided_retrieval_disambiguation.md) | [`.ots`](01_oracle_guided_retrieval_disambiguation.md.ots) |
| 02 | Hierarchical Document-Frequency Calibrated Memory Fusion | `HDCM-Fusion` | Exact corpus n-gram indexing, Sparse-PoE & sticky HMM fusion | [02_hierarchical_df_calibrated_memory_fusion.md](02_hierarchical_df_calibrated_memory_fusion.md) | [`.ots`](02_hierarchical_df_calibrated_memory_fusion.md.ots) |
| 03 | Multi-Layer Trajectory Copy Verification | `MLTC-Verify` | Frozen-backbone depth-trajectory copy verification | [03_multi_layer_trajectory_copy_verification.md](03_multi_layer_trajectory_copy_verification.md) | [`.ots`](03_multi_layer_trajectory_copy_verification.md.ots) |
| 04 | Gapped & Boilerplate-Filtered Morphological Copy | `GBMC` | Indel-tolerant multi-view local copy & boilerplate suppression | [04_gapped_morphology_aware_local_copy.md](04_gapped_morphology_aware_local_copy.md) | [`.ots`](04_gapped_morphology_aware_local_copy.md.ots) |
| 05 | Dual-Timescale Closed-Loop Document Adapter | `DT-CLDA` | Strictly causal test-time fast-weight document adaptation | [05_dual_timescale_closed_loop_doc_adapter.md](05_dual_timescale_closed_loop_doc_adapter.md) | [`.ots`](05_dual_timescale_closed_loop_doc_adapter.md.ots) |
| 06 | Entropy-Gated Top-K Competitive Logit Refiner | `EG-CLR` | Softmax rank-bottleneck breakout with exact `LSE` conservation | [06_top_k_competitive_logit_refiner.md](06_top_k_competitive_logit_refiner.md) | [`.ots`](06_top_k_competitive_logit_refiner.md.ots) |
| 07 | Causal Bidirectional Parity Reranker | `CBPR` | Two-step forward-backward consistency reranking over `Top-K` | [07_causal_bidirectional_parity_reranker.md](07_causal_bidirectional_parity_reranker.md) | [`.ots`](07_causal_bidirectional_parity_reranker.md.ots) |
| 08 | Manifold-Aware Subsystem Merging & Morphological Tail Shrinkage | `MASM-MTS` | Geometry-preserving checkpoint merging & zero-FLOP head denoising | [08_manifold_aware_checkpoint_merging_and_morph_shrinkage.md](08_manifold_aware_checkpoint_merging_and_morph_shrinkage.md) | [`.ots`](08_manifold_aware_checkpoint_merging_and_morph_shrinkage.md.ots) |

## OpenTimestamps Verification

Each discovery document is anchored via [OpenTimestamps](https://opentimestamps.org/) with a companion `.ots` proof file committed alongside it.

- **Web verification:** Drop any `0X_*.md` file and its corresponding `0X_*.md.ots` file onto https://opentimestamps.org/
- **CLI upgrade & verification:**
  ```bash
  # Upgrade pending calendar proofs once confirmed in a Bitcoin block (~1-2 hours after stamping)
  ots upgrade 0*.md.ots

  # Verify against a Bitcoin node / explorer
  ots verify 0*.md.ots
  ```

## License

MIT License — see [LICENSE](LICENSE).
