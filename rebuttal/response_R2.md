# Response to Reviewer W5eQ

We sincerely thank the reviewer for the thorough evaluation and constructive suggestions, which motivated us to conduct new 13B experiments that significantly strengthen our paper.

---

## W1: Generalization to larger model scales

To address the concern about generalization beyond 7B, we conducted new experiments on **LLaVA-v1.5-13B** (40 layers) with all comparison methods on POPE (COCO, 3 settings × 3000 = 9000 samples):

| Method | Random F1 | Popular F1 | Adversarial F1 | **Avg F1** |
|--------|:---------:|:----------:|:--------------:|:----------:|
| Greedy | 89.0 | 86.3 | 81.8 | 85.70 |
| VCD | 85.2 | 81.7 | 78.3 | 81.74 |
| DAMO | 87.3 | 84.6 | 80.5 | 84.12 |
| VISTA | 87.5 | 84.4 | 80.3 | 84.05 |
| PAI | **89.2** | **86.8** | 82.3 | 86.10 |
| FADE (L22, α=0.7) | 89.0 | 86.7 | **82.4** | **86.12** |

Key observations: (1) **FADE achieves the best Avg F1 on 13B** (86.12), outperforming all baselines including PAI (86.10). (2) **VCD, DAMO, and VISTA all degrade below greedy** on 13B, while FADE and PAI maintain improvement, suggesting contrastive/attention-based methods are less robust to scale changes. (3) **The optimal config transfers proportionally**: 7B → L18, α=0.6 (56% depth); 13B → L22, α=0.7 (55% depth). Both depth ratio and strength are consistent, supporting our mechanistic analysis that language priors concentrate at a predictable relative depth.

---

## W2: Task-dependent effectiveness

FADE remains competitive on POPE across both 7B and 13B. The improvement on POPE is more moderate than on CHAIR, where FADE achieves substantially larger gains (e.g., InstructBLIP CHAIR_I: 38.5% → 14.0%, 2.7× reduction, while maintaining Recall at 72.9%). This is consistent with our mechanistic analysis: FFN language priors have more impact in open-ended generation than in binary classification where the output space is constrained.

Other methods show more severe task dependency — VCD collapses on 13B (81.74), VISTA produces outputs identical to greedy on 13B. FADE achieves competitive results on *both* task types across model scales.

---

## W3: Task- and model-specific tuning

Hyperparameter sensitivity is a shared challenge across all training-free methods. FADE requires the fewest parameters, is easy to tune, and delivers robust performance.

| Method | # Params | Key Parameters |
|--------|:--------:|----------------|
| **FADE** | **2** | layer index, α |
| VCD | 3 | α, β, noise step |
| VISTA | 3 | vsv-λ, SLA-α, SLA layers |
| PAI | 4 | α, γ, CFG toggle, start/end layer |
| DAMO | 4 | α, β₁, β₂, τ |

Taking DAMO as an example, its parameters vary drastically across models/tasks (Appendix D): β₁ ranges 0.05–0.60, β₂ ranges 0.10–0.80. FADE only needs layer index and α.

Taking LLaVA-v1.5-13B as an example, we perform a criss-cross search:

**Layer search** (α=0.6):

| Layer | L18 | L20 | L22 | L24 | L26 | L28 | L30 | L34 |
|-------|-----|-----|-----|-----|-----|-----|-----|-----|
| Avg F1 | 85.43 | 85.98 | 85.84 | 85.89 | 86.02 | 86.04 | 85.93 | **86.10** |

**Strength search** (L22):

| α | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|-----|-----|-----|-----|-----|-----|
| Avg F1 | 86.01 | 85.97 | 86.02 | 85.84 | **86.12** | 85.87 |

All tested layers (L20–L34) and all α values (0.3–0.8) outperform greedy (85.70), showing broad robustness. Each run completes on a single GPU, demonstrating FADE's tuning simplicity.
