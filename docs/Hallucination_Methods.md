# Hallucination Mitigation Methods

This document details the implementation and hyperparameter verification for each hallucination mitigation method in this repository.

## Overview

| Method | Venue | Paper | Official Code | Status |
|--------|-------|-------|---------------|--------|
| PAI | ECCV 2024 | [arXiv](https://arxiv.org/abs/2407.21771) | [GitHub](https://github.com/LALBJ/PAI) | ✅ Verified |
| VISTA | ICML 2025 | [OpenReview](https://openreview.net/forum?id=h3pxqJPJO4) | [GitHub](https://github.com/LzVv123456/VISTA) | ✅ Verified |
| DAMO | ICLR 2025 | [OpenReview](https://openreview.net/forum?id=vDJufFc9PO) | [GitHub](https://github.com/baobao1911/DAMO-Hallucination) | ✅ Verified |
| VTI | ICLR 2025 Spotlight | [OpenReview](https://openreview.net/forum?id=qAyAWJRe8O) | [GitHub](https://github.com/HYU-NLP/VTI) | ✅ Implemented |
| OPERA | CVPR 2024 | [arXiv](https://arxiv.org/abs/2311.17911) | [GitHub](https://github.com/shikiw/OPERA) | ✅ Implemented |

---

## PAI (Paying More Attention to Image)

**Paper**: "Paying More Attention to Image: A Training-Free Method for Alleviating Hallucination in LVLMs" (ECCV 2024)

### Method Overview

PAI enhances image token attention weights before softmax and uses Classifier-Free Guidance (CFG) to amplify image-conditioned predictions.

**Attention Modification Formula**:
```
a'_img = |a_img| * α + a_img
```

**CFG Formula**:
```
logits = (1 + γ) * logits_pos - γ * logits_neg
```

### Official Hyperparameters

From **Section 5.1** of the paper:

| Model Type | α (Attention) | γ (CFG) | CFG Enabled |
|------------|---------------|---------|-------------|
| Linear Projector (LLaVA, Shikra) | 0.5-0.6 | 1.1 | Yes |
| Resampler (Minigpt4) | 0.2 | 1.1 | Yes |

### Implementation

**Source**: `llava/decode/pai_attention.py`, `llava/decode/pai_cfg.py`

```python
# Attention modification (pai_attention.py:107-110)
attn_weights[:, :, -1, img_start_idx:img_end_idx] = (
    attn_weights[:, :, -1, img_start_idx:img_end_idx].abs() * alpha
    + attn_weights[:, :, -1, img_start_idx:img_end_idx]
)
```

### Verified Parameters

| Model | α | γ | CFG | Source |
|-------|---|---|-----|--------|
| LLaVA-1.5-7B | 0.5 | 1.1 | ✓ | Section 5.1 |
| mPLUG-Owl2 | 0.5 | 1.1 | ✓ | (See note) |

> **Note**: mPLUG-Owl2 uses 64 visual tokens (resampler-style), similar to Minigpt4. The paper suggests α=0.2 for resampler models, but we use α=0.5 as default since mPLUG-Owl2 is not explicitly mentioned in the paper.

### Usage

```bash
# LLaVA POPE
bash scripts/v1_5/7b/pope_decode.sh --decode pai --dataset coco

# mPLUG-Owl2 CHAIR
bash scripts/mplug_owl2/chair.sh --decode pai
```

---

## VISTA (Visual and Textual Intervention for Steering Attention)

**Paper**: "Steering Attention for Vision-Language Models with Enhanced Grounding" (ICML 2025)

### Method Overview

VISTA uses two techniques:
1. **VSV (Visual Steering Vector)**: Adds a direction vector to hidden states to enhance visual grounding
2. **SLA (Self-Logits Augmentation)**: Mixes early layer logits with final layer logits

**VSV Computation**:
```
direction = PCA(h_pos - h_neg)
h' = h + λ * direction
```

**SLA Formula**:
```
logits = (1 - α) * logits_final + α * logits_early
```

### Official Hyperparameters

From **Official GitHub** repository:

| Benchmark | vsv-lambda | sla-alpha | sla-layers |
|-----------|------------|-----------|------------|
| POPE | 0.01 | 0.3 | 25,30 |
| CHAIR | 0.17 | 0.3 | 25,30 |

### Implementation

**Source**: `llava/decode/vista_utils.py`, `llava/decode/vista_steering.py`

```python
# SLA mixing (vista_utils.py:201)
mixed_logits = (1 - sla_alpha) * final_logits + sla_alpha * early_logits
```

### Verified Parameters

| Model | Task | vsv-λ | sla-α | layers | Source |
|-------|------|-------|-------|--------|--------|
| LLaVA | POPE | 0.01 | 0.3 | 25,30 | Official GitHub |
| LLaVA | CHAIR | 0.17 | 0.3 | 25,30 | Official GitHub |
| mPLUG | POPE | 0.01 | 0.3 | 25,30 | Official GitHub |
| mPLUG | CHAIR | 0.17 | 0.3 | 25,30 | Official GitHub |

### Usage

```bash
# POPE (Official: VSV + SLA, vsv-lambda=0.01)
bash scripts/v1_5/7b/pope_decode.sh --decode vista --dataset coco --vsv --sla

# CHAIR (Official: VSV + SLA, vsv-lambda=0.17)
bash scripts/v1_5/7b/chair.sh --decode vista --vsv --sla
```

---

## DAMO (Decoding by Accumulating Activations Momentum)

**Paper**: "DAMO: Decoding by Accumulating Activations Momentum for Mitigating Hallucinations in Vision-Language Models" (ICLR 2025)

### Method Overview

DAMO enforces decoding consistency across layers using momentum-inspired aggregation. When cosine similarity between aggregated previous hidden states and current hidden states falls below a threshold, it applies a correction.

**Aggregation Formula** (Soft Weight):
```
weights[i] = α^(n-i-1)  # Later layers get higher weights
```

**Correction Formula**:
```
if cos_sim < τ:
    hidden = β1 * current + β2 * aggregated
```

### Official Hyperparameters

From **Table 6** of the paper:

| Model | Task | α | β1 | β2 | τ |
|-------|------|---|----|----|---|
| LLaVA | POPE | 0.7 | 0.20 | 0.40 | -0.30 |
| LLaVA | MME | 0.7 | 0.05 | 0.20 | -0.30 |
| mPLUG-Owl2 | POPE | 0.7 | 0.40 | 0.60 | -0.30 |
| mPLUG-Owl2 | MME | 0.7 | 0.60 | 0.80 | -0.30 |

> **Note**: CHAIR is open-ended generation similar to MME, so we use MME parameters for CHAIR evaluations.

### Implementation

**Source**: `llava/decode/damo_utils.py`, `llava/decode/damo_layers.py`, `llava/decode/layer_aggregator.py`

```python
# Soft weight aggregation (layer_aggregator.py:66-67)
exponents = torch.arange(n - 1, -1, -1, dtype=torch.float32, device=device)
weights = torch.pow(self.alpha, exponents)

# Correction (damo_layers.py:144-147)
if cos_sim < self.damo_state.tau:
    corrected_hidden = beta1 * hidden_states + beta2 * agg_hidden
```

### Verified Parameters

| Model | Task | α | β1 | β2 | τ | Source |
|-------|------|---|----|----|---|--------|
| LLaVA | POPE | 0.7 | 0.20 | 0.40 | -0.30 | Table 6 |
| LLaVA | CHAIR | 0.7 | 0.05 | 0.20 | -0.30 | Table 6 (MME) |
| mPLUG | POPE | 0.7 | 0.40 | 0.60 | -0.30 | Table 6 |
| mPLUG | CHAIR | 0.7 | 0.60 | 0.80 | -0.30 | Table 6 (MME) |

### Usage

```bash
# LLaVA POPE
bash scripts/v1_5/7b/pope_decode.sh --decode damo --dataset coco

# mPLUG-Owl2 CHAIR (uses MME parameters)
bash scripts/mplug_owl2/chair.sh --decode damo
```

---

## VTI (Visual and Textual Intervention)

**Paper**: "Look, Think, and Speak: A Visual Intervention Strategy in Large Vision-Language Models" (ICLR 2025 Spotlight)

### Method Overview

VTI computes intervention directions from demonstrations and applies them during generation.

### Implementation

**Source**: `llava/decode/vti_utils.py`, `llava/decode/vti_steering.py`

### Default Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| alpha-visual | 0.9 | Visual direction strength |
| alpha-textual | 0.9 | Textual direction strength |
| num-demos | 50 | Number of demos for direction computation |

### Usage

```bash
# VTI with both directions
bash scripts/v1_5/7b/pope_decode.sh --decode vti --dataset coco

# VTI visual only
bash scripts/v1_5/7b/pope_decode.sh --decode vti --no-vti-textual
```

---

## OPERA (Over-trust Penalty and Retrospection-Allocation)

**Paper**: "OPERA: Alleviating Hallucination in Multi-Modal Large Language Models via Over-Trust Penalty and Retrospection-Allocation Strategy" (CVPR 2024)

### Implementation

**Source**: `llava/decode/opera_utils.py`, `llava/decode/opera_beamsearch.py`

### Default Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| scale-factor | 50 | Penalty scale factor |
| threshold | 15 | Over-trust threshold |
| num-attn-candidates | 5 | Number of attention candidates |
| num-beams | 5 | Beam search width |

### Usage

```bash
bash scripts/v1_5/7b/pope_decode.sh --decode opera --dataset coco
```

---

## Verification Checklist

When adding a new hallucination mitigation method, follow this checklist:

### 1. Paper & Code Sources
- [ ] Download paper from venue (CVPR/ICCV/ECCV/NeurIPS/ICML/ICLR)
- [ ] Find official GitHub repository
- [ ] Check OpenReview for discussion and clarifications

### 2. Hyperparameter Verification
- [ ] Find hyperparameters in paper (usually in Experiments or Appendix)
- [ ] Cross-check with official GitHub code
- [ ] Note model-specific and task-specific variations

### 3. Implementation Verification
- [ ] Compare core formulas with paper equations
- [ ] Verify implementation matches official code
- [ ] Test with official hyperparameters

### 4. Documentation
- [ ] Add method to this document
- [ ] Include paper link, code link
- [ ] Document all hyperparameters with sources
- [ ] Add usage examples

---

## References

1. **PAI**: Liang et al., "Paying More Attention to Image: A Training-Free Method for Alleviating Hallucination in LVLMs", ECCV 2024
2. **VISTA**: Liu et al., "Steering Attention for Vision-Language Models with Enhanced Grounding", ICML 2025
3. **DAMO**: Bao et al., "DAMO: Decoding by Accumulating Activations Momentum for Mitigating Hallucinations in Vision-Language Models", ICLR 2025
4. **VTI**: Kim et al., "Look, Think, and Speak: A Visual Intervention Strategy in Large Vision-Language Models", ICLR 2025 Spotlight
5. **OPERA**: Huang et al., "OPERA: Alleviating Hallucination in Multi-Modal Large Language Models via Over-Trust Penalty and Retrospection-Allocation Strategy", CVPR 2024
