# LLaVA-Hallucination

Hallucination mitigation methods for Large Vision-Language Models (LVLMs), based on [LLaVA](https://github.com/haotian-liu/LLaVA).

## Supported Methods

| Method | Paper | Description |
|--------|-------|-------------|
| **PAI** | [ECCV 2024](https://arxiv.org/abs/2407.21771) | Paying More Attention to Image |
| **VISTA** | [CVPR 2025](https://arxiv.org/abs/2412.04609) | Visual Information Steering |
| FastV | [CVPR 2024](https://arxiv.org/abs/2403.06764) | Visual Token Pruning |
| PDrop | - | Progressive Dropout |
| SparseVLM | - | Sparse Visual Token |

## Quick Start

### Installation

```bash
conda create -n llava python=3.10 -y
conda activate llava
pip install -e .
```

### POPE Evaluation

```bash
# Greedy baseline
bash scripts/v1_5/7b/pope_decode.sh --decode greedy --dataset gqa

# PAI - Attention Only
bash scripts/v1_5/7b/pope_decode.sh --decode pai --dataset gqa

# PAI - Attention + CFG
bash scripts/v1_5/7b/pope_decode.sh --decode pai --dataset gqa --cfg

# VISTA - VSV Only
bash scripts/v1_5/7b/pope_decode.sh --decode vista --dataset gqa --vsv

# VISTA - VSV + SLA
bash scripts/v1_5/7b/pope_decode.sh --decode vista --dataset gqa --vsv --sla
```

### Script Options

```bash
bash scripts/v1_5/7b/pope_decode.sh --help

Common:
  --decode     Decoding strategy: greedy, pai, vista (default: greedy)
  --dataset    Dataset: coco, gqa, aokvqa (default: gqa)
  --token      Visual token number (default: 576)

PAI options:
  --alpha      Attention amplification (default: 0.2)
  --cfg        Enable CFG
  --gamma      CFG guidance scale (default: 2.0)

VISTA options:
  --vsv        Enable Visual Steering Vector
  --vsv-lambda VSV strength (default: 0.1)
  --sla        Enable Self-Logits Augmentation
  --sla-layers SLA layers (default: 25,30)
  --sla-alpha  SLA mix weight (default: 0.3)
```

---

## PAI Method

**PAI (Paying More Attention to Image)** reduces hallucination by amplifying attention weights on image tokens before softmax.

### Core Implementation

```python
# Before softmax, amplify attention on image tokens
attn_weights[:, :, -1, img_start:img_end] = (
    attn_weights[:, :, -1, img_start:img_end].abs() * alpha
    + attn_weights[:, :, -1, img_start:img_end]
)
attn_weights = softmax(attn_weights)
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `alpha` | 0.2 | Attention amplification coefficient |
| `gamma` | 2.0 | CFG guidance scale (only when `--cfg`) |
| `start_layer` | 2 | Start layer for modification |
| `end_layer` | 32 | End layer for modification |

---

## VISTA Method

**VISTA (Visual Information Steering for Reducing VLM Hallucination)** injects visual steering vectors into MLP layers.

### Two Mechanisms

1. **VSV (Visual Steering Vector)**: Computes activation difference between with/without image, uses PCA to find visual direction, injects into MLP layers
2. **SLA (Self-Logits Augmentation)**: Uses early layer hidden states to compute logits, mixes with final layer logits

### Core Implementation

```python
# VSV: Compute steering vector
hidden_with_image - hidden_without_image -> PCA -> visual_direction

# Inject into MLP output
x_out = normalize(normalize(x) + lambda * vsv) * original_norm
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `vsv_lambda` | 0.1 | VSV injection strength |
| `sla_layers` | "25,30" | Early layers for SLA |
| `sla_alpha` | 0.3 | SLA mix weight |

---

## Files Structure

```
llava/decode/
├── __init__.py
├── pai_attention.py    # PAI attention modification
├── pai_cfg.py          # PAI CFG logits processor
├── decode_utils.py     # PAI config
├── vista_layers.py     # VISTA VSV layer injection
├── vista_steering.py   # VISTA VSV computation
└── vista_utils.py      # VISTA config
```

## Visual Token Pruning

```bash
# FastV
bash scripts/v1_5/7b/pope.sh fastv 128

# PDrop
bash scripts/v1_5/7b/pope.sh pdrop 128
```

## Citation

```bibtex
@article{liu2024pai,
  title={Paying More Attention to Image: A Training-Free Method for Alleviating Hallucination in LVLMs},
  author={Liu, Shi and others},
  journal={ECCV},
  year={2024}
}

@article{wu2024vista,
  title={VISTA: Visual Integrated System for Tailored Assistance},
  author={Wu, et al.},
  journal={CVPR},
  year={2025}
}

@article{liu2023llava,
  title={Visual Instruction Tuning},
  author={Liu, Haotian and Li, Chunyuan and Wu, Qingyang and Lee, Yong Jae},
  journal={NeurIPS},
  year={2023}
}
```

## Acknowledgement

- [LLaVA](https://github.com/haotian-liu/LLaVA)
- [PAI](https://github.com/LALBJ/PAI)
- [VISTA](https://github.com/LzVv123456/VISTA)
