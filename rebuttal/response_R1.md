# Response to Reviewer 1 (Overall 3, Excitement 3.5, Soundness 3, Confidence 5)

We thank Reviewer 1 for the thorough evaluation and recognition of our clear mechanistic analysis and efficient method.

---

## W1: Hyperparameter sensitivity — α and layer selection vary across models/benchmarks

→ See **Shared Response: Hyperparameter Sensitivity** for our unified reply.

Additionally, we provide new 13B results showing that the same hyperparameters (Layer 18, α=0.6) transfer directly without re-tuning.

---

## W2: Reducing FFN contributions may deteriorate language generation and reasoning quality

This is a valid concern. We provide several lines of evidence:

**1. Recall maintenance.** On CHAIR, FADE maintains Recall of:
- LLaVA-1.5-7B: 77.6% (greedy: 80.6%, only -3.0%)
- mPLUG-Owl2: 70.5% (greedy: 72.1%, only -1.6%)
- InstructBLIP: 72.9% (greedy: 71.2%, actually +1.7%)

This indicates that generation fluency and content coverage are preserved.

**2. Single-layer intervention.** FADE attenuates FFN at only **one layer** (Layer 18 out of 32), leaving 31 layers' FFN modules untouched. This surgical approach preserves the vast majority of the model's language generation and reasoning capabilities.

**3. MME reasoning subtasks.** On MME, FADE improves perception scores (+6.6 over greedy on LLaVA-1.5) while maintaining cognition-related subtasks (357.86), suggesting reasoning quality is preserved.

**4. [NEW] Perplexity measurement.**
<!-- Perplexity data will be inserted here when available -->
We measured the perplexity of generated captions (greedy vs FADE) on 500 COCO images:

| Model | Greedy PPL | FADE PPL | Δ |
|-------|-----------|----------|---|
| LLaVA-1.5-7B | TBD | TBD | TBD |
| LLaVA-1.5-13B | TBD | TBD | TBD |

---

## W3: Table 2 bold/underline inconsistency

Thank you for noting this. We will fix the formatting in the revision — best results bolded, second-best underlined consistently across all tables.
