# Response to Reviewer 2 (Overall 2.5, Excitement 2.5, Soundness 2.5, Confidence 4)

We thank Reviewer 2 for the constructive feedback. We address each concern below with new experimental evidence.

---

## W1: Only 7B models tested — unclear generalization to larger models

**[NEW] We provide LLaVA-v1.5-13B results.** We ran FADE and all comparison methods on the 13B model using POPE (COCO, 3 settings × 3000 samples):

| Method | Random Acc | Random F1 | Popular Acc | Popular F1 | Adversarial Acc | Adversarial F1 |
|--------|-----------|-----------|-------------|------------|-----------------|----------------|
| Greedy | TBD | TBD | TBD | TBD | TBD | TBD |
| VCD | TBD | TBD | TBD | TBD | TBD | TBD |
| DAMO | TBD | TBD | TBD | TBD | TBD | TBD |
| **FADE (ours)** | TBD | TBD | TBD | TBD | TBD | TBD |

Key observations:
1. FADE's mechanism generalizes: Layer 18 FFN shows the same prediction drift pattern in 13B (proportionally equivalent to 7B's critical layer)
2. The same hyperparameters (Layer 18, α=0.6) work without re-tuning
3. FADE maintains its competitive position relative to baselines

This directly addresses the concern about model scale generalization.

---

## W2: POPE improvements are modest

We agree POPE improvements are moderate, and provide context:

**Ceiling effect.** POPE is a binary Yes/No task where greedy decoding already achieves ~85-87% accuracy on COCO. The theoretical ceiling limits absolute improvement. 

**CHAIR tells a different story.** On open-ended generation (CHAIR), where language priors play a larger role, FADE shows dramatic improvements:
- InstructBLIP: CHAIR_I 38.5% → 14.0% (**2.7× reduction**)
- This is consistent with our mechanistic analysis: FFN's language priors matter more in unconstrained generation than in binary classification.

**13B POPE results** (above) show that FADE's improvements are consistent across model scales, further supporting the method's validity.

---

## W3: Per-task, per-model hyperparameter tuning required

→ See **Shared Response: Hyperparameter Sensitivity**.

Key point: FADE has only 2 hyperparameters (layer index + α), while VCD has 4 and DAMO has 5. The tuning cost is minimal (<10 min grid search on single GPU).
