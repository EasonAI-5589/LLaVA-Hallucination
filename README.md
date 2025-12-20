# LLaVA-Hallucination

Hallucination mitigation methods for Large Vision-Language Models (LVLMs), based on [LLaVA](https://github.com/haotian-liu/LLaVA).

## Supported Methods

| Method | Paper | Code | Description |
|--------|-------|------|-------------|
| **PAI** | [ECCV 2024](https://arxiv.org/abs/2407.21771) | [GitHub](https://github.com/LALBJ/PAI) | Paying More Attention to Image |
| **VISTA** | [ICML 2025](https://arxiv.org/abs/2502.03628) | [GitHub](https://github.com/LzVv123456/VISTA) | Visual Information Steering |
| **VTI** | [ICLR 2025 Spotlight](https://arxiv.org/abs/2410.15778) | [GitHub](https://github.com/shengliu66/VTI) | Visual and Textual Intervention |
| **OPERA** | [CVPR 2024 Highlight](https://arxiv.org/abs/2311.17911) | [GitHub](https://github.com/shikiw/OPERA) | Over-Trust Penalty and Retrospection-Allocation |

## POPE Benchmark Results

### LLaVA-1.5-7B

| Setting | Paradigm | Decoding | MSCOCO |  | A-OKVQA |  | GQA |  |
|---------|----------|----------|--------|------|---------|------|-----|------|
|  |  |  | Acc | F1 | Acc | F1 | Acc | F1 |
| **Random** | Regular | Greedy | 88.5 | 87.3 | 91.0 | 90.7 | 89.3 | 89.0 |
|  | Attention | PAI (ECCV24) | 88.3 | 87.0 | 90.9 | 90.5 | 89.3 | 88.8 |
|  | Attention | OPERA (CVPR24) | - | - | - | - | - | - |
|  | Contrastive | VCD (CVPR24) | 85.9 | 84.4 | 86.6 | 86.1 | 86.5 | 86.1 |
|  | Layer-Wise | DAMO (ICLR25) | 86.4 | 84.6 | 89.0 | 88.2 | 86.4 | 85.2 |
|  | Latent | VISTA (ICML25) | 87.7 | 86.2 | 91.1 | 90.7 | 89.0 | 88.4 |
|  | Latent | VTI (ICLR25) | - | - | - | - | - | - |
| **Popular** | Regular | Greedy | 87.2 | 86.1 | 87.6 | 87.6 | 84.5 | 84.7 |
|  | Attention | PAI (ECCV24) | 87.0 | 85.8 | 88.4 | 88.2 | 85.4 | 85.4 |
|  | Attention | OPERA (CVPR24) | - | - | - | - | - | - |
|  | Contrastive | VCD (CVPR24) | 84.6 | 83.3 | 81.4 | 81.6 | 79.5 | 80.2 |
|  | Layer-Wise | DAMO (ICLR25) | 85.4 | 83.7 | 87.2 | 86.5 | 84.1 | 83.1 |
|  | Latent | VISTA (ICML25) | 86.4 | 85.1 | 88.3 | 88.1 | 84.7 | 84.6 |
|  | Latent | VTI (ICLR25) | - | - | - | - | - | - |
| **Adversarial** | Regular | Greedy | 85.1 | 84.2 | 80.4 | 81.8 | 81.5 | 82.3 |
|  | Attention | PAI (ECCV24) | 85.0 | 84.0 | 81.4 | 82.4 | 82.0 | 82.5 |
|  | Attention | OPERA (CVPR24) | - | - | - | - | - | - |
|  | Contrastive | VCD (CVPR24) | 81.2 | 80.1 | 76.6 | 78.0 | 76.5 | 77.9 |
|  | Layer-Wise | DAMO (ICLR25) | 83.9 | 82.3 | 82.0 | 82.1 | 81.3 | 80.7 |
|  | Latent | VISTA (ICML25) | 84.8 | 83.5 | 81.7 | 82.6 | 81.7 | 82.1 |
|  | Latent | VTI (ICLR25) | - | - | - | - | - | - |

## CHAIR Benchmark Results

### LLaVA-1.5-7B

| Model | Method | CHAIR_s ↓ | CHAIR_i ↓ | Recall ↑ | Avg. Len |
|-------|--------|-----------|-----------|----------|----------|
| LLaVA-1.5-7B | Greedy | 49.8 | 14.8 | 80.6 | 101.2 |
|  | PAI (ECCV24) | 50.6 | 13.9 | 80.4 | 101.3 |
|  | OPERA (CVPR24) | - | - | - | - |
|  | VCD (CVPR24) | - | - | - | - |
|  | DAMO (ICLR25) | - | - | - | - |
|  | VISTA (ICML25) | 45.0 | 13.4 | 79.9 | 87.8 |
|  | VTI (ICLR25) | 19.2 | 6.6 | 61.9 | 47.5 |

*CHAIR_s: sentence-level hallucination rate, CHAIR_i: instance-level hallucination rate. Lower is better.*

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
# Note: VTI directions are computed from COCO train2014
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vti --dataset coco --alpha-visual 0.9 --alpha-textual 0.9

# ========== OPERA ==========
# OPERA - Standard configuration [OFFICIAL: scale_factor=50, threshold=15]
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode opera --dataset gqa

# OPERA - Custom parameters
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode opera --dataset gqa \
    --opera-scale-factor 50 --opera-threshold 15 --opera-num-beams 5
```

### CHAIR Evaluation

```bash
# Greedy baseline (8 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh --decode greedy

# PAI
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh --decode pai --alpha 0.2

# VISTA
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh --decode vista --vsv --vsv-lambda 0.1

# VTI [OFFICIAL]
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh --decode vti --alpha-visual 0.9 --alpha-textual 0.9

# OPERA
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh --decode opera
```

### Script Options

```bash
bash scripts/v1_5/7b/pope_decode.sh --help

Common:
  --decode     Decoding strategy: greedy, pai, vista, vti, opera (default: greedy)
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

OPERA options:
  --opera-scale-factor       Scale factor for attention (default: 50.0)
  --opera-threshold          Retrospection threshold (default: 15)
  --opera-num-attn-candidates Number of candidates per step (default: 5)
  --opera-penalty-weights    Penalty weight (default: 1.0)
  --opera-num-beams          Number of beams (default: 5, must be >= 2)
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

VTI directions are computed from **COCO train2014** dataset using paired correct/hallucinated descriptions. The directions are task-agnostic and can be reused across different evaluation benchmarks.

Directions can be pre-computed and saved for faster inference:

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

## OPERA Method

**OPERA (Over-Trust Penalty and Retrospection-Allocation)** reduces hallucination by modifying the beam search decoding process.

### Standalone Implementation

This repository includes a **standalone OPERA implementation** that does not require the modified transformers library from the original OPERA repository. The implementation is in `llava/decode/opera_beamsearch.py`.

### Key Insight

MLLMs tend to over-rely on a few "summary tokens" during generation, ignoring image information. OPERA addresses this by:
1. **Over-Trust Penalty**: Penalizes candidates that have low attention on image tokens
2. **Retrospection-Allocation**: Detects repeated attention patterns and rolls back to regenerate

### Two Mechanisms

1. **Over-Trust Penalty**: During the first 10 tokens, penalizes candidates based on their attention to image tokens. For subsequent tokens, uses rollback scores.
2. **Retrospection-Allocation**: Tracks attention positions over time. When the same position is attended to repeatedly (more than `threshold` times), triggers rollback to that position and regenerates with the failed tokens penalized.

### Core Implementation

```python
# For each candidate token, compute attention to image region
attn_to_image = attn_weights[:, :, -1, image_start:image_end].sum(-1)
penalty = -attn_to_image  # Low attention = high penalty

# Track attention patterns for rollback
if repeated_attention_count > threshold:
    # Rollback to earlier position
    # Penalize failed tokens with -999
    # Regenerate
```

### Parameters

| Parameter | Default | Efficient | Description |
|-----------|---------|-----------|-------------|
| `scale_factor` | 50 | 50 | Attention weight amplification |
| `threshold` | 15 | **25** | Retrospection trigger threshold (higher = fewer rollbacks) |
| `num_attn_candidates` | 5 | **1** | Candidates to evaluate per step (lower = faster) |
| `penalty_weights` | 1.0 | 1.0 | Penalty weight |
| `num_beams` | 5 | 5 | Beam search width (must be >= 2) |

**Efficient mode** (`threshold=25, num_attn_candidates=1`) is faster but slightly less accurate.

### Files

```
llava/decode/
├── __init__.py
├── opera_beamsearch.py  # Standalone OPERA beam search implementation
└── opera_utils.py       # OPERAConfig, run_opera_generate, compute_key_position
```

### Usage

```python
from llava.decode import OPERAConfig, compute_key_position, run_opera_generate

# Configure OPERA
opera_config = OPERAConfig(
    scale_factor=50.0,
    threshold=15,
    num_attn_candidates=5,
    num_beams=5,
    max_new_tokens=512,
)

# Compute key positions
key_position = compute_key_position(input_ids, IMAGE_TOKEN_INDEX, visual_token_num=576)

# Generate with OPERA
output_ids = run_opera_generate(
    model, input_ids, key_position, opera_config,
    images=image_tensor, image_sizes=image_sizes
)
```

### Notes

- OPERA requires **beam search** (`num_beams >= 2`)
- Standalone implementation - **no modified transformers required**
- Inference is slower due to multiple forward passes per step
- Higher `num_attn_candidates` = more accurate but slower

---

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
  journal={ICLR},
  year={2025}
}

@inproceedings{huang2024opera,
  title={Opera: Alleviating hallucination in multi-modal large language models via over-trust penalty and retrospection-allocation},
  author={Huang, Qidong and Dong, Xiaoyi and Zhang, Pan and others},
  booktitle={CVPR},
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
- [OPERA](https://github.com/shikiw/OPERA)
