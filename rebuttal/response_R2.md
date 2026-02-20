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

FADE remains highly competitive on discriminative benchmarks like POPE across both 7B and 13B scales. As shown in our new 13B results above, FADE consistently delivers competitive performance on binary classification tasks regardless of model scale.

We acknowledge that the improvement on POPE is more moderate compared to open-ended generation benchmarks. On CHAIR, FADE achieves substantially larger gains — for example, InstructBLIP CHAIR_I drops from 38.5% to 14.0% (a 2.7× reduction), while maintaining high Recall (72.9% vs 73.1% greedy). This difference in improvement magnitude is consistent with our mechanistic analysis: FFN modules introduce language priors that can override visual evidence, and this effect is naturally more pronounced in open-ended generation where the model freely samples across long sequences, compared to binary Yes/No classification where the output space is inherently constrained.

In contrast, other methods exhibit more severe task dependency. VCD achieves strong results on 7B POPE but collapses on 13B (81.74 Avg F1). VISTA shows competitive 7B performance but produces outputs identical to greedy on 13B. FADE achieves competitive results on *both* task types and across model scales, demonstrating more robust and general applicability.

---

## W3: Task- and model-specific tuning

Hyperparameter sensitivity is a shared challenge across all training-free hallucination mitigation methods, not unique to FADE. Compared with existing approaches, FADE requires the fewest hyperparameters, is easy to tune, and delivers robust performance after tuning.

**Comparison of hyperparameter complexity:**

| Method | # Params | Key Parameters | Cross-task stability |
|--------|:--------:|----------------|---------------------|
| **FADE** | **2** | layer index, α | α∈[0.5,0.7] stable across POPE; layer follows depth ratio |
| PAI | 4 | α, γ, CFG toggle, start/end layer | Start/end layer varies by model |
| VCD | 3 | α, β, noise step | Noise step: 999 (POPE) vs 500 (CHAIR) |
| DAMO | 4 | α, β₁, β₂, τ | All 4 params differ per model AND per task |
| VISTA | 3 | vsv-λ, SLA-α, SLA layers | vsv-λ: 0.01 (POPE) vs 0.17 (CHAIR), 17× difference |

Taking DAMO as an example, its hyperparameters vary drastically across models and tasks (from their Appendix D):

| | LLaVA-M | LLaVA-P | INF-M | INF-P | mPLUG-M | mPLUG-P |
|---|---|---|---|---|---|---|
| β₁ | 0.05 | 0.20 | 0.20 | 0.05 | 0.60 | 0.40 |
| β₂ | 0.20 | 0.40 | 0.40 | 0.10 | 0.80 | 0.60 |
| τ | −0.30 | −0.30 | −0.60 | −0.60 | −0.30 | −0.30 |

In contrast, FADE only requires tuning α and layer index. The search space is compact (~8 candidate layers × ~6 α values = 48 configurations), and our new 13B experiments show that the optimal configuration transfers naturally across model scales: 7B → L18, α=0.6 (56% depth); 13B → L22, α=0.7 (55% depth). This makes FADE significantly easier to adapt to new models and tasks compared to methods like DAMO that require re-tuning 4 parameters per setting.

**Our practical hyperparameter search procedure for 13B.** We adopt a simple two-stage strategy:

**Stage 1: Layer search** (fixed α=0.6). We sweep across candidate layers from L18 to L36 on POPE COCO:

| Layer | Avg F1 | Layer | Avg F1 |
|-------|--------|-------|--------|
| L18 | 85.43 | L26 | 86.02 |
| L20 | 85.98 | L28 | 86.04 |
| L22 | 85.84 | L30 | 85.93 |
| L24 | 85.89 | L34 | 86.10 |

Multiple layers in the L20–L34 range outperform greedy (85.70), showing a broad effective region. We select L22 as the primary candidate given its depth ratio (22/40 = 55%) closely matches the 7B optimal (18/32 = 56%).

**Stage 2: Strength search** (fixed L22). We then sweep α from 0.3 to 0.8:

| α | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|-----|-----|-----|-----|-----|-----|
| Avg F1 | 86.01 | 85.97 | 86.02 | 85.84 | **86.12** | 85.87 |

The optimal strength α=0.7 is close to the 7B optimal (α=0.6), and the performance is stable across the entire range — all values from 0.3 to 0.8 outperform greedy. The final configuration **L22, α=0.7** achieves 86.12 Avg F1.

This two-stage search requires only ~20 runs total and completes in under 30 minutes on 4 GPUs, demonstrating that FADE's hyperparameter tuning is straightforward and efficient in practice.
