# Response to Reviewer 9ivK

We sincerely thank the reviewer for the insightful and constructive feedback. The questions raised have helped us clarify the novelty of our approach and strengthen the experimental analysis. We address each concern below.

---

## W1: Novelty compared to ICLR'25 papers

We have carefully studied both papers and clarified the distinctions.

**Neo et al. (2410.07149)** study visual token processing in VLMs via attention knockout experiments. Their analysis does not decompose FFN vs. attention contributions, does not investigate language priors, and does not propose any hallucination mitigation method. The connection to FADE is limited to the shared use of logit lens.

**ReDeEP (2410.11414)** analyzes FFN and attention in text-only RAG, finding that Knowledge FFNs over-inject parametric knowledge. While both works identify FFN as a source of undesired knowledge, our contributions are distinct in the following ways:

1. **Different research question.** ReDeEP characterizes *what happens* during hallucination: FFNs over-inject knowledge and Copying Heads fail. Our work asks *what distinguishes* correct from hallucinated predictions. Through contrastive analysis (Table 1), we find that attention contributions are comparable for both correct and hallucinated samples (+1.2 vs +0.8), while FFN at critical layers shows opposing behavior (+8.4 for correct vs -3.5 for hallucinated). This identifies FFN as the divergence point between correct and incorrect outputs—a finding that requires comparing both cases and is absent from ReDeEP's analysis.

2. **Different conclusion about attention.** ReDeEP finds Copying Heads fail to retain external context, requiring dual intervention (amplify attention + reduce FFN). We find attention reliably aggregates visual evidence even for hallucinated samples. This qualitatively different conclusion about attention's reliability leads to a simpler method: FFN attenuation alone suffices.

3. **Prediction drift.** We trace prediction trajectories across all layers (Figure 3), discovering that correct predictions established in intermediate layers are overridden by FFN in later layers. This dynamic view of how hallucination develops layer-by-layer is not present in ReDeEP's static correlation analysis.

We will add a discussion paragraph in Related Work to explicitly position FADE relative to these concurrent works.

---

## W2: Inconsistent performance and failure analysis

We provide analysis of the cases the reviewer identified:

**CHAIR LLaVA (FADE vs VISTA):** VISTA achieves lower CHAIR_S (19.2%) but at severe Recall cost (62.6% vs 80.6% baseline), over-suppressing generation. FADE achieves a more balanced trade-off (CHAIR_S=46.6%, Recall=78.7%). The optimal choice depends on whether minimizing hallucination rate or preserving coverage is prioritized.

**InstructBLIP POPE vs CHAIR:** InstructBLIP uses Q-Former with only 32 visual tokens (vs 576 for LLaVA). On POPE (binary Yes/No), visual information is already sufficient for most questions, leaving limited room for improvement. On CHAIR (free-form captioning), FFN-driven language priors have more opportunities to inject hallucinated objects across longer sequences—explaining the dramatic CHAIR_I reduction (38.5%→14.0%) despite modest POPE gains.

**When FADE is less effective:** FADE targets hallucination caused by language priors overriding visual evidence. It is less effective when:
1. Hallucination stems from **visual encoding failures** (ambiguous/occluded objects where attention itself lacks sufficient visual signal)
2. The task requires **strong parametric knowledge** where FFN contributions are beneficial (e.g., MME cognition subtasks)

We will add a failure analysis discussion.

---

## W3: Hyperparameter sensitivity

We clarify that **within each task type, FADE is stable**: optimal α∈[0.5, 0.7] and layer 18 generalize across LLaVA-1.5 and mPLUG-Owl2 for POPE (Figures 5a-d). The variation is primarily across task types (POPE α=0.6 vs MME α=0.02), reflecting genuine differences in how much tasks rely on FFN knowledge.

This cross-task sensitivity is **shared by all baselines**:
- VCD uses different noise steps for POPE (999) vs CHAIR (500)
- VISTA uses different vsv-λ for POPE (0.01) vs CHAIR (0.17)

FADE's tuning burden is comparable—and in fact lighter, with only 2 hyperparameters vs 3–4 for other methods.

For practical deployment, **α=0.5 at layer 18 provides consistent POPE improvement across all tested models** and can serve as a default starting point.
