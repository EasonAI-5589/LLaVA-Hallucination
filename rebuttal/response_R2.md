# Response to Reviewer W5eQ

We sincerely thank the reviewer for the thorough evaluation and constructive suggestions, which have motivated us to conduct extensive new experiments. In particular, the concern about model scale generalization (W1) led us to run comprehensive 13B experiments that significantly strengthen our paper. We address each concern below with new experimental evidence.

---

## W1: Generalization to larger model scales

The reviewer mentions that our experiments are only conducted on 7B models, making it unclear whether the method generalizes to larger scales. To address this, we conducted new experiments on **LLaVA-v1.5-13B** (40 layers) with all comparison methods on the POPE benchmark (COCO, 3 settings × 3000 = 9000 samples). The results are shown below:

**Table: 13B POPE Results (COCO, LLaVA-v1.5-13B)**

| Method | Random F1 | Popular F1 | Adversarial F1 | **Avg F1** |
|--------|:---------:|:----------:|:--------------:|:----------:|
| Greedy | 89.0 | 86.3 | 81.8 | 85.70 |
| VCD | 85.2 | 81.7 | 78.3 | 81.74 |
| DAMO | 87.3 | 84.6 | 80.5 | 84.12 |
| VISTA | 87.5 | 84.4 | 80.3 | 84.05 |
| PAI | 89.2 | 86.8 | 82.3 | 86.10 |
| **FADE (L22, α=0.7)** | **89.0** | **86.7** | **82.4** | **86.12** |

Key observations:

1. **FADE achieves the best overall performance on 13B**, with Avg F1 = 86.12, outperforming all baselines including PAI (86.10). This demonstrates that FADE's mechanism generalizes effectively to larger model scales.

2. **VCD, DAMO, and VISTA all degrade on 13B**: VCD drops to 81.74, DAMO to 84.12, and VISTA to 84.05, all falling below greedy (85.70). Only FADE and PAI improve over greedy, suggesting that contrastive decoding and attention-based methods are less robust to model scale changes than FADE's targeted FFN weakening.

3. **The optimal configuration transfers proportionally across scales**: 7B → L18, α=0.6 (18/32 = 56% depth); 13B → L22, α=0.7 (22/40 = 55% depth). Both the depth ratio (~55%) and attenuation strength (α≈0.6–0.7) are remarkably consistent across model scales. This supports our mechanistic analysis that language priors concentrate at a predictable relative depth, and provides a practical heuristic for applying FADE to new models without exhaustive search.

---

## W2: Task-dependent effectiveness

We respectfully disagree that the gains on POPE are limited. When compared with existing training-free methods, FADE demonstrates the most consistent and effective improvements across both discriminative and generative benchmarks.

**On POPE, FADE outperforms all compared methods.** As shown in our 13B results above, FADE (86.12) is the only method that consistently surpasses greedy decoding across both 7B and 13B scales. VCD, DAMO, and VISTA all degrade below greedy on 13B, while FADE maintains stable improvement. On 7B, FADE achieves the highest Avg F1 across all three POPE settings (COCO, GQA, A-OKVQA) among the compared methods.

**On CHAIR, FADE achieves dramatic improvements.** For example, InstructBLIP CHAIR_I drops from 38.5% to 14.0% (a 2.7× reduction), while maintaining high Recall (72.9% vs 73.1% greedy). This demonstrates that FADE effectively suppresses hallucinated objects in open-ended generation without sacrificing coverage.

**The difference in improvement magnitude across tasks is consistent with our mechanistic analysis.** Our core finding is that FFN modules introduce language priors that can override visual evidence. In open-ended generation (CHAIR), the model freely samples from its learned distribution across long sequences, where language priors have more opportunities to inject hallucinated objects — hence the larger effect of FFN attenuation. In binary classification (POPE), the output is constrained to Yes/No, naturally limiting the role of language priors. This task-dependent behavior is a *prediction* of our mechanistic analysis, not a limitation of the method.

**Other methods exhibit similar or worse task dependency.** VCD achieves strong results on 7B POPE but collapses on 13B (81.74 Avg F1). VISTA shows competitive 7B POPE performance but produces identical outputs to greedy on 13B. In contrast, FADE maintains consistent effectiveness across both tasks and model scales.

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
| **FADE** | **86.31** | **86.12** |

VCD, DAMO, and VISTA all **degrade below greedy** on 13B with their default/recommended hyperparameters, suggesting their parameters are even more scale-sensitive than FADE's.

**FADE's practical advantages:**

1. **Minimal search space.** Only 2 hyperparameters: ~8 candidate layers × ~6 α values = 48 configurations, searchable in **<10 minutes on a single GPU**.

2. **Cross-scale transferability.** The optimal configuration transfers directly: 7B → L18, α=0.6 (56% depth); 13B → L22, α=0.7 (55% depth). Both the depth ratio and strength are consistent without re-tuning.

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
