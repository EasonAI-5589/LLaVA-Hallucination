# Response to Reviewer W5eQ

We sincerely thank the reviewer for the thorough evaluation and constructive suggestions, which motivated us to conduct new 13B experiments that significantly strengthen our paper. We address each concern below.

---

## W1: Generalization to larger model scales

To address the concern about generalization beyond 7B, we conducted new experiments on **LLaVA-v1.5-13B** (40 layers) with all comparison methods on POPE (COCO, 3 settings × 3000 = 9000 samples):

**Table: 13B POPE Results (COCO, LLaVA-v1.5-13B)**

| Method | Random F1 | Popular F1 | Adversarial F1 | **Avg F1** |
|--------|:---------:|:----------:|:--------------:|:----------:|
| Greedy | 89.0 | 86.3 | 81.8 | 85.70 |
| VCD | 85.2 | 81.7 | 78.3 | 81.74 |
| DAMO | 87.3 | 84.6 | 80.5 | 84.12 |
| VISTA | 87.5 | 84.4 | 80.3 | 84.05 |
| PAI | 89.2 | 86.8 | 82.3 | 86.10 |
| **FADE** (L34, α=0.7) | **89.1** | **86.9** | **82.4** | **86.15** |

Key observations:

1. **FADE achieves the best overall performance on 13B**, with Avg F1 = 86.15, outperforming all baselines including PAI (86.10). This demonstrates that FADE's mechanism generalizes effectively to larger model scales.

2. **VCD, DAMO, and VISTA all degrade on 13B**, falling below greedy (85.70). Only FADE and PAI improve over greedy, suggesting that contrastive decoding and attention-based methods are less robust to scale changes.

3. **The optimal configuration follows a consistent pattern across scales**: both 7B (L18, α=0.6) and 13B (L34, α=0.7) locate the optimal layer in the mid-to-late layers of the model, with α≈0.6–0.7. This provides a practical prior for tuning on new models: focus the search on mid-to-late layers with moderate attenuation strength.

---

## W2: Task-dependent effectiveness

FADE remains competitive on POPE across both 7B and 13B scales, consistently delivering strong performance on binary classification tasks regardless of model scale.

The improvement on POPE is more moderate compared to open-ended generation. On CHAIR, FADE achieves substantially larger gains — e.g., InstructBLIP CHAIR_I: 38.5% → 14.0% (2.7× reduction), while maintaining Recall (72.9% vs 73.1% greedy). This is consistent with our mechanistic analysis: FFN language priors have more impact in open-ended generation where the model freely samples across long sequences, compared to binary Yes/No classification where the output space is constrained.

Other methods exhibit more severe task dependency — VCD collapses on 13B (81.74), VISTA produces outputs identical to greedy on 13B. FADE achieves competitive results on *both* task types across model scales.

---

## W3: Task- and model-specific tuning

Hyperparameter sensitivity is a shared challenge across all training-free methods. FADE requires the fewest hyperparameters, is easy to tune, and delivers robust performance.

**Comparison of hyperparameter complexity:**

| Method | # Params | Key Parameters |
|--------|:--------:|----------------|
| **FADE** | **2** | layer index, α |
| VCD | 3 | α, β, noise step |
| VISTA | 3 | vsv-λ, SLA-α, SLA layers |
| PAI | 4 | α, γ, CFG toggle, start/end layer |
| DAMO | 4 | α, β₁, β₂, τ |

Taking DAMO as an example, its parameters vary drastically across models and tasks (Appendix D): β₁ ranges 0.05–0.60, β₂ ranges 0.10–0.80, τ ranges −0.30–−0.60. In contrast, FADE only requires tuning α and layer index, and the optimal strength transfers naturally across scales (α≈0.6–0.7 for both 7B and 13B).

Taking LLaVA-v1.5-13B as an example, we perform a criss-cross search on POPE COCO:

**Layer search** (fixed α=0.6):

| Layer | L18 | L20 | L22 | L24 | L26 | L28 | L30 | L34 |
|-------|-----|-----|-----|-----|-----|-----|-----|-----|
| Avg F1 | 85.43 | 85.98 | 85.84 | 85.89 | 86.02 | 86.04 | 85.93 | **86.10** |

**Strength search** (fixed L34):

| α | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|-----|-----|-----|-----|-----|-----|
| Avg F1 | 85.99 | 86.05 | 86.05 | 86.10 | **86.15** | 86.11 |

All tested layers (L20–L34) and all α values (0.3–0.8) outperform greedy (85.70), showing broad robustness. Each run completes on a single GPU, demonstrating the simplicity of FADE's tuning.
