# Response to Reviewer 3 (Overall 3, Excitement 3, Soundness 3, Confidence 4)

We thank Reviewer 3 for recognizing FADE's simplicity (one-line modification) and efficiency (3% overhead vs VISTA's 73%).

---

## W1: Core mechanism overlaps with ICLR 2025 works (arxiv 2410.07149 and 2410.11414)

We appreciate this important point and clarify the distinctions:

**2410.07149 (Neo et al., "Towards Interpreting Visual Information Processing in VLMs"):**
- Analyzes how visual token *representations* evolve across layers and how object information is extracted at the last token position
- Focus: **visual token localization and refinement**
- They do NOT propose any intervention method
- They do NOT identify FFN as the source of language priors
- **Our contribution**: We provide a *quantitative decomposition* (Eq. 3-4) showing attention pushes toward correct answers (+1.2) while FFN actively pushes toward incorrect answers (-3.5), and propose a targeted intervention.

**2410.11414 (Sun et al., "ReDeEP", ICLR 2025):**
- Studies hallucination in **Retrieval-Augmented Generation (RAG)**
- Their "Knowledge FFNs" = FFNs storing factual knowledge conflicting with *retrieved documents*
- **Our setting**: Vision-language hallucination where conflict is between *visual evidence* (attention) and *language priors* (FFN)
- The mechanism, task domain, and intervention strategy are **entirely different**
- ReDeEP uses FFN/attention scores for *detection*; FADE directly *mitigates* during inference.

**Summary of novelty:**
1. First quantitative attention vs. FFN decomposition for VLM hallucination (correct-direction metric, Eq. 3-4)
2. Identification of Layer 18 as the critical decision layer across multiple architectures
3. Simplest and most efficient intervention: single-layer FFN attenuation with one hyperparameter

We will add explicit discussion of these works in the Related Work section.

---

## W2: Inconsistent gains — FADE worse than VISTA on CHAIR for LLaVA

This reflects a fundamental **precision-recall trade-off**:

| Method | CHAIR_S ↓ | Recall ↑ |
|--------|-----------|----------|
| Greedy | 49.8 | 80.6 |
| **VISTA** | **19.2** | 62.6 |
| **FADE** | 43.2 | 77.6 |

VISTA achieves low CHAIR_S by aggressively steering representations, but at the cost of **severely reduced Recall** (62.6% vs 80.6%, a loss of 18%). This means VISTA generates less hallucination partly because it generates less content overall.

FADE maintains high Recall (77.6%, only -3.0%) while still reducing CHAIR_S by 13.3%. We believe **maintaining coverage while reducing hallucination** is more practically useful.

For InstructBLIP, the story is different: FADE shows **dramatic CHAIR improvement** (CHAIR_I: 38.5% → 14.0%, 2.7× reduction) with comparable Recall, demonstrating architecture-dependent effectiveness.

---

## W3: Hyperparameter sensitivity — per-model per-task tuning

→ See **Shared Response: Hyperparameter Sensitivity**.

Additionally, our new 13B results (see response to R2) confirm that the same Layer 18 + α=0.6 configuration works across model scales.

---

## Summary of Planned Revisions

1. Add explicit comparison with 2410.07149 and 2410.11414 in Related Work
2. Add "When FADE Works and When It Doesn't" analysis paragraph
3. Add 13B experimental results
4. Add perplexity/fluency measurements
5. Fix Table 2 formatting inconsistencies
