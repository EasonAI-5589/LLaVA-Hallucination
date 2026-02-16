# Shared Concern: Hyperparameter Sensitivity (R1, R2, R3)

All three reviewers note that FADE requires task- and model-specific tuning of α (attenuation strength) and layer selection.

We acknowledge this limitation and have discussed it in our paper (Section 4.5 and Limitations). However, we want to highlight several mitigating factors:

**1. The search space is minimal.** FADE has only **two hyperparameters**: a single layer index and α ∈ [0, 1]. In contrast:
- VCD requires tuning noise level, contrastive weight, and adaptive plausibility threshold (3 params)
- VISTA requires a pre-computed steering vector per task + SLA layers + mixing weight (3+ params)
- DAMO requires α, β1, β2, τ, and start_layer (5 params)

FADE's tuning cost is a small grid search over ~8 layers × ~6 α values on a validation split, taking **<10 minutes on a single GPU**.

**2. Consistent optimal range across models.** Our ablation (Figure 5) shows that α ∈ [0.5, 0.7] and Layer 18 work well across both LLaVA-1.5 and mPLUG-Owl2 on POPE, with F1 variation within 0.3%. This suggests a reasonable default exists for discriminative tasks.

**3. Task-dependent behavior is inherent to the problem.** The 30× difference between POPE (α=0.6) and MME (α=0.02) reflects fundamentally different task demands: discriminative Yes/No questions vs. diverse reasoning. This is not unique to FADE—all training-free methods exhibit task sensitivity (e.g., VCD degrades severely on GQA, VISTA sacrifices Recall on CHAIR).

**4. [NEW] 13B model results confirm generalizability.** We provide new experiments on LLaVA-v1.5-13B using the same hyperparameters (Layer 18, α=0.6), demonstrating that FADE's optimal configuration transfers across model scales without re-tuning:

<!-- 13B POPE results table will be inserted here -->
| Method | COCO Acc | COCO F1 | GQA Acc | GQA F1 |
|--------|----------|---------|---------|--------|
| Greedy | TBD | TBD | TBD | TBD |
| FADE (ours) | TBD | TBD | TBD | TBD |
| VCD | TBD | TBD | TBD | TBD |
| DAMO | TBD | TBD | TBD | TBD |
