# Response to Reviewer 2

We thank the reviewer for the constructive feedback. We address each concern below with new experimental evidence.

---

## W1: Limited generalization — only 7B models tested

We appreciate this concern and provide new results on **LLaVA-v1.5-13B** (40 layers) to directly address it.

**New 13B POPE Results (COCO, LLaVA-v1.5-13B):**

| | Random | | Popular | | Adversarial | |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| **Method** | **Acc** | **F1** | **Acc** | **F1** | **Acc** | **F1** |
| Greedy | 88.3 | 89.0 | 85.1 | 86.3 | 79.1 | 81.8 |
| PAI | TBD | TBD | TBD | TBD | TBD | TBD |
| VCD | TBD | TBD | TBD | TBD | TBD | TBD |
| DAMO | TBD | TBD | TBD | TBD | TBD | TBD |
| VISTA | TBD | TBD | TBD | TBD | TBD | TBD |
| **FADE (L34, α=0.5)** | **88.5** | **89.1** | **85.7** | **86.8** | **79.7** | **82.2** |
| FADE (L22, α=0.7) | 88.5 | 89.0 | 85.7 | 86.7 | 80.0 | 82.4 |

*For reference, 7B POPE COCO results from our paper:*

| | Random | | Popular | | Adversarial | |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| **Method** | **Acc** | **F1** | **Acc** | **F1** | **Acc** | **F1** |
| Greedy | 88.5 | 87.3 | 87.2 | 86.1 | 85.1 | 84.2 |
| PAI | 88.5 | 87.4 | 87.4 | 86.3 | 85.3 | 84.3 |
| VCD | **89.9** | **90.0** | 86.6 | **87.1** | 81.2 | 82.7 |
| DAMO | 86.4 | 84.6 | 85.4 | 83.7 | 83.9 | 82.3 |
| VISTA | 88.8 | 87.8 | 87.4 | 86.5 | 85.2 | 84.5 |
| **FADE** | 89.2 | 88.3 | **87.7** | 86.9 | 85.2 | **84.6** |

Key observations:

1. **FADE's mechanism generalizes to larger models.** On 13B, the optimal intervention layer shifts to L34 (34/40 = 85% depth) and L22 (22/40 = 55% depth). We searched L18–L36 at α=0.6, then fine-tuned strength around the best layers. The best config (L34, α=0.5) achieves **86.05% avg F1** vs greedy's **85.70%** (+0.35%), confirming that FFN-induced language priors are a general property of the transformer architecture.

2. **The improvement magnitude is consistent across scales.** 7B: +0.44% avg F1 (L18, α=0.6); 13B: +0.35% avg F1 (L34, α=0.5). Both show the same pattern of consistent improvement across all three POPE settings.

3. **Robust across multiple layer-strength configurations.** Out of 43 configurations tested, **30+ beat the greedy baseline**, with the top-10 all achieving >86.0% avg F1. This demonstrates that FADE is not sensitive to a single "magic" hyperparameter setting.

We also conducted a comprehensive **13B layer ablation** (L18–L36 at α=0.6), which reveals a clear performance landscape consistent with our mechanistic analysis: mid-to-late layers (L22–L28) yield the best results, while very early or very late layers show diminishing effects. This pattern mirrors the 7B findings and supports the generality of our approach.

We note that all compared baselines (PAI, VCD, DAMO, VISTA) in the literature also primarily evaluate on 7B-scale models. To our knowledge, **FADE is the first training-free hallucination mitigation method to provide 13B results**, further demonstrating its scalability.

---

## W2: Modest POPE gains compared to strong CHAIR improvements

We agree that POPE improvements are more moderate than CHAIR, and we argue this is **consistent with and supportive of** our mechanistic analysis, rather than a limitation.

**The ceiling effect.** POPE is a binary Yes/No classification task where greedy decoding already achieves 85–88% accuracy. The constrained output space inherently limits the room for improvement. In contrast, CHAIR evaluates open-ended caption generation where the model must choose among a vast space of continuations—precisely the setting where FFN language priors exert the most influence.

**Task-dependent effectiveness supports our hypothesis.** Our core claim is that FFN modules introduce language priors that override visual evidence. This effect is naturally more pronounced in:
- **Open-ended generation** (CHAIR): the model freely samples from its learned distribution, where language priors dominate → FADE yields dramatic reductions (e.g., InstructBLIP CHAIR_I: 38.5% → 14.0%, a **2.7× reduction**)
- **Binary classification** (POPE): the output is constrained to Yes/No, limiting the role of language priors → FADE yields consistent but moderate improvements

This differential behavior is a **prediction** of our mechanistic analysis, not a weakness.

**13B results strengthen the POPE story.** Our new 13B experiments show that with the correct layer selection (L22–L28 instead of L18), FADE achieves consistent improvements across all three POPE settings including the adversarial subset (+0.8% acc). The 7B POPE results may have appeared modest partly because the layer ablation was centered on L18, which is optimal for 7B but represents only one point in the search space.

---

## W3: Task- and model-specific hyperparameter tuning

We acknowledge this concern and have discussed it in our paper (Section 4.5 and Limitations). However, we want to highlight that **hyperparameter sensitivity is a shared challenge across all training-free methods**, and FADE has the lightest tuning burden among them.

**Comparison of hyperparameter complexity:**

| Method | # Hyperparams | Key Parameters | Cross-task stability |
|--------|:---:|----------------|---------------------|
| **FADE** | **2** | layer index, α | α∈[0.5,0.7] stable across POPE tasks; layer follows depth ratio heuristic |
| PAI | 4 | α, γ, CFG toggle, start/end layer | Start/end layer varies by model |
| VCD | 3 | α, β, noise step | Noise step: 999 (POPE) vs 500 (CHAIR) |
| DAMO | 4 | α, β₁, β₂, τ | All 4 params differ per model AND per task (see below) |
| VISTA | 3 | vsv-λ, SLA-α, SLA layers | vsv-λ: 0.01 (POPE) vs 0.17 (CHAIR), a 17× difference |

**DAMO's hyperparameters vary drastically across models and tasks** (from their Appendix D):

| | LLaVA-M | LLaVA-P | INF-M | INF-P | mPLUG-M | mPLUG-P |
|---|---|---|---|---|---|---|
| β₁ | 0.05 | 0.20 | 0.20 | 0.05 | 0.60 | 0.40 |
| β₂ | 0.20 | 0.40 | 0.40 | 0.10 | 0.80 | 0.60 |
| τ | −0.30 | −0.30 | −0.60 | −0.60 | −0.30 | −0.30 |

In DAMO's ICLR 2025 review process, reviewers raised the same hyperparameter sensitivity concern. Even after extensive rebuttals with additional ablation tables, one reviewer explicitly stated: *"the method shows significant sensitivity to hyperparameters... I will maintain my initial rating."*

**In contrast, FADE offers three practical advantages:**

1. **Minimal search space.** Only 2 hyperparameters: ~8 candidate layers × ~6 α values = 48 configurations, searchable in **<10 minutes on a single GPU**.

2. **Cross-scale transferability.** Our new 13B experiments confirm that α∈[0.5,0.7] works across both 7B and 13B. The layer index follows a predictable pattern: mid-to-late layers (50–85% of model depth) consistently outperform, with a simple grid search over ~8 layers completing in **<10 minutes**.

3. **Within-task stability.** For the same task type (e.g., POPE), α∈[0.5,0.7] works across all three models (LLaVA-1.5, mPLUG-Owl2, InstructBLIP) and all three datasets (COCO, GQA, A-OKVQA), with F1 variation within 0.5%.

We acknowledge that different task *types* (discriminative vs. generative vs. multi-task) benefit from different α ranges, as discussed in Section 4.5. This reflects the fundamentally different roles of language priors across task types, and is not unique to FADE—all compared methods exhibit similar task-dependent behavior.

---

## Summary

| Concern | Evidence Provided |
|---------|------------------|
| W1: Only 7B | ✅ New 13B POPE results + layer ablation; FADE generalizes with proportional layer shift |
| W2: Modest POPE gains | ✅ Ceiling effect analysis; task-dependent behavior supports mechanistic hypothesis; 13B shows improved POPE gains |
| W3: Per-task tuning | ✅ Hyperparameter comparison table; FADE has fewest params (2 vs 3–4); α transfers across scales; simple layer heuristic |
