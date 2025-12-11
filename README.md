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
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode greedy --dataset gqa

# PAI - Attention Only (recommended)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode pai --dataset gqa

# PAI - Attention + CFG (official)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode pai --dataset gqa --cfg

# VISTA - VSV Only
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vista --dataset gqa --vsv

# VISTA - VSV + SLA (official)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vista --dataset gqa --vsv --sla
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

### Files

```
llava/decode/
├── __init__.py
├── pai_attention.py    # Attention modification
├── pai_cfg.py          # CFG logits processor
└── decode_utils.py     # PAI config and utilities
```

---

## VISTA Method

**VISTA (Visual Information Steering for Reducing VLM Hallucination)** injects visual steering vectors into MLP layers to reinforce visual information.

### Two Mechanisms

1. **VSV (Visual Steering Vector)**: Computes activation difference between with/without image, uses PCA to find visual direction, injects into MLP layers
2. **SLA (Self-Logits Augmentation)**: Uses early layer hidden states to compute logits, mixes with final layer logits

### Core Implementation

```python
# VSV: Compute steering vector from hidden states difference
h_with_image = model(input_ids, images=image)
h_without_image = model(input_ids, images=None)
diff = h_with_image - h_without_image
visual_direction = PCA(diff).components_[0]

# Inject VSV into MLP output
x_normalized = normalize(x, dim=-1)
x_out = normalize(x_normalized + lambda * vsv, dim=-1) * original_norm
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `vsv_lambda` | 0.1 | VSV injection strength (paper: 0.1-0.17) |
| `sla_layers` | "25,30" | Early layers for SLA logits |
| `sla_alpha` | 0.3 | SLA mix weight |

### Files

```
llava/decode/
├── __init__.py
├── vista_layers.py     # VSVLayer, add/remove_vsv_layers
├── vista_steering.py   # ForwardTracer, obtain_vsv, PCA
└── vista_utils.py      # VISTAConfig
```

---

## Visual Token Pruning

```bash
# FastV
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope.sh fastv 128

# PDrop
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope.sh pdrop 128
```

## Citation

```bibtex
@article{liu2024pai,
  title={Paying More Attention to Image: A Training-Free Method for Alleviating Hallucination in LVLMs},
  author={Liu, Shi and others},
  journal={ECCV},
  year={2024}
}

@article{huang2024vista,
  title={VISTA: A Visual and Textual Attention Dataset for Interpreting Multimodal Models},
  author={Huang, et al.},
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
