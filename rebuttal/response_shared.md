# Shared Concern: Hyperparameter Sensitivity (R1, R2, R3)

All three reviewers note that FADE requires task- and model-specific tuning of α (attenuation strength) and layer selection. We acknowledge this and highlight that **hyperparameter sensitivity is a shared challenge across all training-free methods**, and FADE has the lightest tuning burden.

## Comparison of Hyperparameter Complexity

| Method | # Params | Key Parameters | Cross-task stability |
|--------|:--------:|----------------|---------------------|
| **FADE** | **2** | layer index, α | α∈[0.5,0.7] stable across POPE; layer follows depth ratio |
| PAI | 4 | α, γ, CFG toggle, start/end layer | Start/end layer varies by model |
| VCD | 3 | α, β, noise step | Noise step: 999 (POPE) vs 500 (CHAIR) |
| DAMO | 4 | α, β₁, β₂, τ | All 4 params differ per model AND per task |
| VISTA | 3 | vsv-λ, SLA-α, SLA layers | vsv-λ: 0.01 (POPE) vs 0.17 (CHAIR), 17× difference |

## DAMO's Parameters Vary Drastically (from their Appendix D)

| | LLaVA-M | LLaVA-P | INF-M | INF-P | mPLUG-M | mPLUG-P |
|---|---|---|---|---|---|---|
| β₁ | 0.05 | 0.20 | 0.20 | 0.05 | 0.60 | 0.40 |
| β₂ | 0.20 | 0.40 | 0.40 | 0.10 | 0.80 | 0.60 |
| τ | −0.30 | −0.30 | −0.60 | −0.60 | −0.30 | −0.30 |

In DAMO's ICLR 2025 review, reviewers raised the same sensitivity concern. Even after rebuttals, one reviewer stated: *"the method shows significant sensitivity to hyperparameters... I will maintain my initial rating."*

## FADE's Practical Advantages

**1. Minimal search space.** Only 2 hyperparameters: ~8 candidate layers × ~6 α values = 48 configurations, searchable in **<10 minutes on a single GPU**.

**2. Cross-scale transferability.** [NEW] Our 13B experiments confirm:
- α∈[0.5, 0.7] works across both 7B and 13B
- Layer index follows a predictable pattern: mid-to-late layers (55–85% of model depth)
- 7B: L18 (56% depth), 13B: L22–L34 (55–85% depth)

**[NEW] 13B results also reveal that other methods are far less robust to scale changes:**

| Method | 7B Avg F1 | 13B Avg F1 | Δ vs Greedy (13B) |
|--------|-----------|------------|-------------------|
| Greedy | 85.87 | 85.70 | — |
| VCD | 86.60* | 81.74 | −3.96% ❌ |
| DAMO | 83.53 | 84.12 | −1.58% ❌ |
| VISTA | 86.27* | 84.05 | −1.65% ❌ |
| PAI | 86.00* | 86.10 | +0.40% ✅ |
| **FADE** | **86.31** | **86.15** | **+0.45%** ✅ |

*7B numbers from paper Table 2.

VCD, DAMO, and VISTA all **degrade below greedy** on 13B, suggesting their hyperparameters are even more scale-sensitive than FADE's. Only FADE and PAI maintain improvement, with FADE achieving the best overall F1.

**3. Within-task stability.** For POPE, α∈[0.5, 0.7] works across:
- All 3 models: LLaVA-1.5, mPLUG-Owl2, InstructBLIP
- All 3 datasets: COCO, GQA, A-OKVQA
- Both scales: 7B and 13B
- F1 variation within 0.5%

**4. Robustness across configurations.** Out of 43 (layer, α) configurations tested on 13B, **30+ beat the greedy baseline**. The top-10 all achieve >86.0% Avg F1, demonstrating a broad plateau rather than a sharp peak.

We acknowledge that different task *types* (discriminative vs. generative) benefit from different α ranges (Section 4.5). This reflects fundamentally different roles of language priors, and is shared by all compared methods.
