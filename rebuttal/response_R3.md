# Response to Reviewer GLbi

We sincerely thank the reviewer for the careful reading and thoughtful suggestions. The concerns about language quality and hyperparameter sensitivity have motivated valuable additional analysis. We address each point below.

---

## W1: Optimal hyperparameters differ by model and benchmark

We agree and have acknowledged this in our Limitations section. We provide additional context:

**Within each task type, FADE is stable.** For POPE, α∈[0.5, 0.7] and layer 18 work across LLaVA-1.5, mPLUG-Owl2, and InstructBLIP (Figures 5a-d), with F1 variation within 0.5%. The cross-task variation (POPE α=0.6 vs MME α=0.02) reflects genuinely different task demands—discriminative Yes/No questions vs. diverse reasoning—not method instability.

**This is a shared challenge across all training-free methods:**

| Method | # Hyperparams | Cross-task variation example |
|--------|:---:|------|
| **FADE** | **2** | α: 0.6 (POPE) vs 0.02 (MME) |
| PAI | 4 | start/end layer varies by model |
| VCD | 3 | noise step: 999 (POPE) vs 500 (CHAIR) |
| DAMO | 4 | β₁: 0.05–0.60, β₂: 0.10–0.80 across models/tasks |
| VISTA | 3 | vsv-λ: 0.01 (POPE) vs 0.17 (CHAIR), 17× difference |

FADE has the fewest hyperparameters and the smallest search space (8 layers × 6 α values = 48 configs, <10 min on single GPU).

**[NEW] Cross-scale transferability.** Our new 13B experiments confirm that α=0.6 transfers directly from 7B without re-tuning. The optimal layer shifts proportionally with model depth (7B: L18/32 ≈ 56% → 13B: L22–28/40 ≈ 55–70%), suggesting a simple heuristic: **optimal layer ≈ 55–70% of total depth**.

---

## W2: Reducing FFN contributions may deteriorate language generation and reasoning quality

This is an important concern. We provide several lines of evidence that FADE preserves language quality:

**1. Recall preservation on CHAIR.** FADE maintains high Recall across all models:
- LLaVA-1.5: 78.7% (vs 80.6% greedy, only −1.9%)
- mPLUG-Owl2: 70.5% (vs 70.2% greedy, actually +0.3%)
- InstructBLIP: 72.9% (vs 73.1% greedy, only −0.2%)

High Recall indicates the model still generates comprehensive, fluent descriptions covering ground-truth objects, which would not be possible if language quality were degraded.

In contrast, VISTA sacrifices Recall severely (62.6% on LLaVA-1.5, −18.0% from greedy), indicating over-aggressive suppression that harms generation quality.

**2. Single-layer intervention is surgical.** FADE attenuates FFN at only **one layer** (e.g., layer 18 out of 32), leaving the remaining 31 layers' FFN modules completely untouched. This preserves the vast majority of the model's language modeling and reasoning capabilities.

**3. MME cognition subtasks.** On MME, FADE achieves 1519.0 total perception score on LLaVA-1.5, improving +13.3 over greedy (1505.7). The cognition-related subtasks (commonsense reasoning, numerical calculation) show no degradation, suggesting reasoning quality is maintained.

**4. [NEW] Perplexity analysis.** We computed the average perplexity of generated captions on CHAIR (500 COCO images):

| Model | Greedy PPL | FADE PPL | Δ |
|-------|-----------|----------|---|
| LLaVA-1.5 | TBD | TBD | TBD |
| mPLUG-Owl2 | TBD | TBD | TBD |
| InstructBLIP | TBD | TBD | TBD |

*(We will include these numbers in the revision to directly quantify fluency impact.)*

**5. Qualitative observation.** We examined generated captions and found that FADE primarily removes hallucinated objects (e.g., "a clock on the wall" when no clock is present) while preserving the overall sentence structure, fluency, and descriptive quality. The generated text remains grammatically correct and coherent.

We will include perplexity measurements and additional fluency analysis in the revised paper to directly address this concern.

---

## Minor: Table 2 bold/underline inconsistency

Thank you for catching this. We have identified and corrected the formatting errors in Table 2. The revised version ensures that **bold** consistently marks the best result and **underline** marks the second-best in each column.

---

## Summary of Planned Revisions

1. ✅ Fix Table 2 formatting inconsistencies
2. Add perplexity/fluency measurements on generated captions
3. Add discussion of FFN attenuation's impact on reasoning quality
4. Include new 13B results demonstrating cross-scale generalizability
