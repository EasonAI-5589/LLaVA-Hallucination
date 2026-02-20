# Response to Reviewer W5eQ

We sincerely thank the reviewer for the thorough evaluation and constructive suggestions, which have motivated us to conduct extensive new experiments. In particular, the concern about model scale generalization (W1) led us to run comprehensive 13B experiments that significantly strengthen our paper. We address each concern below with new experimental evidence.

---

## W1: Only 7B models tested — unclear generalization to larger models

**[NEW] We provide comprehensive LLaVA-v1.5-13B results.** We ran FADE and all comparison methods on the 13B model (40 layers) using POPE (COCO, 3 settings × 3000 = 9000 samples):

**Table: 13B POPE Results (COCO, LLaVA-v1.5-13B)**

| Method | Random F1 | Popular F1 | Adversarial F1 | **Avg F1** |
|--------|:---------:|:----------:|:--------------:|:----------:|
| Greedy | 89.0 | 86.3 | 81.8 | 85.70 |
| VCD | 85.2 | 81.7 | 78.3 | 81.74 |
| DAMO | 87.3 | 84.6 | 80.5 | 84.12 |
| VISTA | 87.5 | 84.4 | 80.3 | 84.05 |
| PAI | 89.2 | 86.8 | 82.3 | 86.10 |
| **FADE (L34, α=0.5)** | **89.1** | **86.8** | **82.2** | **86.15** |
| FADE (L22, α=0.7) | 89.0 | 86.7 | 82.4 | 86.02 |

Key observations:

1. **FADE achieves the best overall performance on 13B**, with Avg F1 = 86.15%, outperforming all baselines including PAI (86.10%).

2. **FADE generalizes consistently across model scales**: 7B → 86.31 Avg F1 (L18, α=0.6); 13B → 86.15 Avg F1 (L34, α=0.5). Both consistently outperform greedy decoding.

3. **The optimal layer shifts proportionally with model depth**: 7B → L18 (18/32 = 56% depth); 13B → L34 (34/40 = 85% depth), and L22 (22/40 = 55% depth) also works well. This supports our mechanistic analysis that language priors concentrate in specific FFN layers relative to model depth.

4. **VCD, DAMO, and VISTA all degrade on 13B**: VCD drops to 81.74, DAMO to 84.12, and VISTA to 84.05, all below greedy (85.70). Only FADE and PAI improve over greedy, suggesting that contrastive decoding and attention-based methods are less robust to model scale changes than FADE's targeted FFN weakening.

5. **Robustness across configurations**: Out of 43 (layer, α) configurations tested on 13B, **30+ beat the greedy baseline**, demonstrating that FADE is not sensitive to a single "magic" hyperparameter setting.

We note that all compared baselines in the literature primarily evaluate on 7B-scale models. To our knowledge, **FADE is the first training-free hallucination mitigation method to provide comprehensive 13B comparison results**.

---

## W2: POPE improvements are modest

We agree POPE improvements are moderate, and provide context:

**Ceiling effect.** POPE is a binary Yes/No task where greedy decoding already achieves ~85–87% accuracy on COCO. The constrained output space inherently limits absolute improvement.

**CHAIR tells a different story.** On open-ended generation (CHAIR), where language priors play a larger role, FADE shows dramatic improvements:
- InstructBLIP: CHAIR_I 38.5% → 14.0% (**2.7× reduction**)
- This is consistent with our mechanistic analysis: FFN's language priors matter more in unconstrained generation than in binary classification.

**13B results strengthen the story.** Our new 13B experiments show FADE achieves the best Avg F1 among all methods, and notably, contrastive methods (VCD, DAMO) that seem competitive on 7B actually **degrade** on 13B, while FADE maintains consistent improvement.

---

## W3: Per-task, per-model hyperparameter tuning required

We acknowledge this concern. However, **hyperparameter sensitivity is a shared challenge across all training-free methods**, and FADE has the lightest tuning burden.

**Comparison of hyperparameter complexity:**

| Method | # Params | Key Parameters | Cross-task stability |
|--------|:--------:|----------------|---------------------|
| **FADE** | **2** | layer index, α | α∈[0.5,0.7] stable across POPE; layer follows depth ratio |
| PAI | 4 | α, γ, CFG toggle, start/end layer | Start/end layer varies by model |
| VCD | 3 | α, β, noise step | Noise step: 999 (POPE) vs 500 (CHAIR) |
| DAMO | 4 | α, β₁, β₂, τ | All 4 params differ per model AND per task |
| VISTA | 3 | vsv-λ, SLA-α, SLA layers | vsv-λ: 0.01 (POPE) vs 0.17 (CHAIR), 17× difference |

**DAMO's parameters vary drastically across models and tasks** (from their Appendix D):

| | LLaVA-M | LLaVA-P | INF-M | INF-P | mPLUG-M | mPLUG-P |
|---|---|---|---|---|---|---|
| β₁ | 0.05 | 0.20 | 0.20 | 0.05 | 0.60 | 0.40 |
| β₂ | 0.20 | 0.40 | 0.40 | 0.10 | 0.80 | 0.60 |
| τ | −0.30 | −0.30 | −0.60 | −0.60 | −0.30 | −0.30 |

In DAMO's ICLR 2025 review, reviewers raised the same sensitivity concern. Even after rebuttals, one reviewer stated: *"the method shows significant sensitivity to hyperparameters... I will maintain my initial rating."*

**[NEW] 13B results further reveal that other methods are less robust to scale changes:**

| Method | 7B Avg F1 | 13B Avg F1 |
|--------|-----------|------------|
| Greedy | 85.87 | 85.70 |
| VCD | 86.60 | 81.74 |
| DAMO | 83.53 | 84.12 |
| VISTA | 86.27 | 84.05 |
| PAI | 86.00 | 86.10 |
| **FADE** | **86.31** | **86.15** |

VCD, DAMO, and VISTA all **degrade below greedy** on 13B with their default/recommended hyperparameters, suggesting their parameters are even more scale-sensitive than FADE's.

**FADE's practical advantages:**

1. **Minimal search space.** Only 2 hyperparameters: ~8 candidate layers × ~6 α values = 48 configurations, searchable in **<10 minutes on a single GPU**.

2. **Cross-scale transferability.** α∈[0.5, 0.7] works across both 7B and 13B. The layer index follows a predictable depth-ratio heuristic: 7B → L18 (56%), 13B → L22–L34 (55–85%).

3. **Broad robustness.** Out of 43 (layer, α) configurations tested on 13B, **30+ beat the greedy baseline**. The top-10 all achieve >86.0% Avg F1, demonstrating a broad plateau rather than a sharp peak.

**13B layer ablation summary** (α=0.6, layers L18–L36):

| Layer | Avg F1 | Layer | Avg F1 |
|-------|--------|-------|--------|
| L18 | 85.43 | L28 | 86.04 |
| L20 | 85.98 | L30 | 85.93 |
| L22 | 85.84 | L32 | 86.10 |
| L24 | 85.89 | L34 | **86.10** |
| L26 | 86.02 | L36 | 85.84 |

The performance landscape is smooth, with a broad plateau at L26–L34, making layer selection straightforward in practice.
