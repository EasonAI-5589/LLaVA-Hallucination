# LLaVA-Hallucination

Hallucination mitigation methods for Large Vision-Language Models (LVLMs), based on [LLaVA](https://github.com/haotian-liu/LLaVA).

## Supported Methods

| Method | Paper | Description |
|--------|-------|-------------|
| **PAI** | [ECCV 2024](https://arxiv.org/abs/2407.21771) | Paying More Attention to Image |
| **VISTA** | [CVPR 2025](https://arxiv.org/abs/2412.04609) | Visual Information Steering |
| **VTI** | [arXiv 2024](https://arxiv.org/abs/2410.15778) | Visual and Textual Intervention |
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

# ========== PAI ==========
# PAI - Attention Only (faster, no CFG overhead)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode pai --dataset gqa

# PAI - Attention + CFG [OFFICIAL: alpha=0.2, gamma=2.0]
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode pai --dataset gqa --cfg --alpha 0.2 --gamma 2.0

# ========== VISTA ==========
# VISTA - VSV Only (faster, no SLA overhead)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vista --dataset gqa --vsv --vsv-lambda 0.1

# VISTA - VSV + SLA [OFFICIAL: lambda=0.1, sla_alpha=0.3]
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vista --dataset gqa --vsv --vsv-lambda 0.1 --sla --sla-alpha 0.3

# ========== VTI ==========
# VTI - Visual + Textual [OFFICIAL: alpha_visual=0.9, alpha_textual=0.9]
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vti --dataset gqa --alpha-visual 0.9 --alpha-textual 0.9

# VTI - Visual Only (disable Textual)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vti --dataset gqa --no-vti-textual

# VTI - Custom alpha (non-official)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vti --dataset gqa --alpha-visual 0.8 --alpha-textual 0.7
```

### Script Options

```bash
bash scripts/v1_5/7b/pope_decode.sh --help

Common:
  --decode     Decoding strategy: greedy, pai, vista, vti (default: greedy)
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

VTI options:
  --vti-visual       Enable Visual direction (default: on)
  --no-vti-visual    Disable Visual direction
  --vti-textual      Enable Textual direction (default: on)
  --no-vti-textual   Disable Textual direction
  --alpha-visual     Visual direction strength (default: 0.9)
  --alpha-textual    Textual direction strength (default: 0.9)
  --num-demos        Number of demos for direction computation (default: 50)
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

| Parameter | Default | Official | Description |
|-----------|---------|----------|-------------|
| `alpha` | 0.2 | 0.2 | Attention amplification coefficient |
| `gamma` | 2.0 | 2.0 | CFG guidance scale (only when `--cfg`) |
| `start_layer` | 2 | 2 | Start layer for modification |
| `end_layer` | 32 | 32 | End layer for modification |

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

| Parameter | Default | Official | Description |
|-----------|---------|----------|-------------|
| `vsv_lambda` | 0.1 | 0.1-0.17 | VSV injection strength |
| `sla_layers` | "25,30" | "25,30" | Early layers for SLA logits |
| `sla_alpha` | 0.3 | 0.3 | SLA mix weight |

### Files

```
llava/decode/
├── __init__.py
├── vista_layers.py     # VSVLayer, add/remove_vsv_layers
├── vista_steering.py   # ForwardTracer, obtain_vsv, PCA
└── vista_utils.py      # VISTAConfig
```

---

## VTI Method

**VTI (Visual and Textual Intervention)** reduces hallucination by injecting pre-computed steering vectors into both Vision Encoder and LLM Decoder.

### Key Difference from VISTA

| Aspect | VISTA | VTI |
|--------|-------|-----|
| **Injection** | LLM Decoder only | Vision Encoder + LLM Decoder |
| **Direction** | With/without image diff | Corrupted/original image + Hallucination/correct text |
| **Computation** | Per-sample (online) | **Pre-computed (offline)** |
| **Inference overhead** | High (2x forward/sample) | **Low (directions cached)** |

### Two Mechanisms

1. **Visual VTI**: Compares corrupted images (99% patches masked) vs original images in Vision Encoder, finds direction representing "missing visual information"
2. **Textual VTI**: Compares hallucinated vs correct descriptions in LLM Decoder, finds direction from hallucination to correct

### Core Implementation

```python
# Visual VTI: corrupted - original (direction = missing info)
h_corrupted = vision_encoder(mask_99%_patches(image))
h_original = vision_encoder(image)
visual_direction = PCA(h_corrupted - h_original).components_[0]

# Textual VTI: correct - hallucinated (direction = truth)
h_correct = llm_decoder(correct_description)
h_hallucinated = llm_decoder(hallucinated_description)
textual_direction = PCA(h_correct - h_hallucinated).components_[0]

# Inject into MLP output (both Vision Encoder and LLM)
x_normalized = normalize(x, dim=-1)
x_out = normalize(x_normalized + 0.1 * alpha * direction, dim=-1) * original_norm
```

### Parameters

| Parameter | Default | Official | Description |
|-----------|---------|----------|-------------|
| `alpha_visual` | 0.9 | 0.9 | Visual direction injection strength |
| `alpha_textual` | 0.9 | 0.9 | Textual direction injection strength |
| `num_demos` | 50 | 50 | Number of demo samples for direction computation |
| `num_trials` | 50 | 50 | Number of corrupted versions per image |
| `mask_ratio` | 0.99 | 0.99 | Patch mask ratio for corrupted images |

### Files

```
llava/decode/
├── __init__.py
├── vti_layers.py       # VTILayer, add/remove_vti_layers
├── vti_steering.py     # obtain_visual_vti, obtain_textual_vti, PCA
├── vti_utils.py        # VTIConfig, compute_vti_directions
└── vti_demos.jsonl     # Demo data with hallucination annotations
```

### Pre-computed Directions

VTI directions can be pre-computed and saved for faster inference:

```python
from llava.decode import VTIConfig, compute_vti_directions, save_vti_directions

# Compute directions
visual_dir, textual_dir = compute_vti_directions(
    model, tokenizer, image_processor,
    demo_file="llava/decode/vti_demos.jsonl",
    data_dir="/path/to/coco",
    vti_config=VTIConfig(num_demos=50)
)

# Save for later use
save_vti_directions(visual_dir, textual_dir, save_dir="./vti_directions")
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

@article{liu2024vti,
  title={Reducing Hallucinations in Vision-Language Models via Latent Space Steering},
  author={Liu, Sheng and others},
  journal={arXiv preprint arXiv:2410.15778},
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
- [VISTA](https://github.com/LzVv123456/VISTA)
- [VTI](https://github.com/shengliu66/VTI)
