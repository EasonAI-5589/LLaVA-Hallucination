# LLaVA-Hallucination

Hallucination mitigation methods for Large Vision-Language Models (LVLMs), based on [LLaVA](https://github.com/haotian-liu/LLaVA).

## Supported Methods

| Method | Paper | Description |
|--------|-------|-------------|
| **PAI** | [ECCV 2024](https://arxiv.org/abs/2407.21771) | Paying More Attention to Image |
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
# PAI - Attention Only (recommended, fast)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode pai --dataset gqa

# PAI - Attention + CFG (official, slower)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode pai --dataset gqa --cfg

# Greedy baseline
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode greedy --dataset gqa
```

### Script Options

```bash
bash scripts/v1_5/7b/pope_decode.sh --help

Options:
  --decode   Decoding strategy: greedy, sampling, beam, pai (default: greedy)
  --dataset  Dataset: coco, gqa, aokvqa (default: gqa)
  --token    Visual token number (default: 576)
  --alpha    PAI alpha, attention amplification (default: 0.2)
  --cfg      Enable CFG (doubles inference time)
  --gamma    PAI gamma, CFG guidance scale (default: 2.0)
```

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
