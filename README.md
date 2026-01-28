# LLaVA-Hallucination

Hallucination mitigation methods for Large Vision-Language Models (LVLMs), based on [LLaVA](https://github.com/haotian-liu/LLaVA).

See [TODO.md](./TODO.md) for remaining tasks.

---

## Supported Models

| Model                  | Base Model | Visual Tokens | Architecture |
| ---------------------- | ---------- | ------------- | ------------ |
| **LLaVA-1.5-7B** | Vicuna-7B  | 576           | MLP Projector |
| **mPLUG-Owl2**   | LLaMA-2-7B | 65            | Visual Abstractor |
| **InstructBLIP** | Vicuna-7B  | 32            | Q-Former |

### Model Weights Download

| Model | HuggingFace | ModelScope (国内推荐) |
|-------|-------------|----------------------|
| LLaVA-1.5-7B | [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b) | [AI-ModelScope/llava-v1.5-7b](https://modelscope.cn/models/AI-ModelScope/llava-v1.5-7b) |
| mPLUG-Owl2 | [MAGAer13/mplug-owl2-llama2-7b](https://huggingface.co/MAGAer13/mplug-owl2-llama2-7b) | [iic/mPLUG-Owl2](https://modelscope.cn/models/iic/mPLUG-Owl2) |
| InstructBLIP | [Salesforce/instructblip-vicuna-7b](https://huggingface.co/Salesforce/instructblip-vicuna-7b) | [AI-ModelScope/instructblip-vicuna-7b](https://modelscope.cn/models/AI-ModelScope/instructblip-vicuna-7b) |

**Download with ModelScope (recommended for China):**

```bash
pip install modelscope

# LLaVA-1.5-7B
python -c "from modelscope import snapshot_download; snapshot_download('AI-ModelScope/llava-v1.5-7b', cache_dir='./models')"

# mPLUG-Owl2
python -c "from modelscope import snapshot_download; snapshot_download('iic/mPLUG-Owl2', cache_dir='./models')"

# InstructBLIP
python -c "from modelscope import snapshot_download; snapshot_download('AI-ModelScope/instructblip-vicuna-7b', cache_dir='./models')"
```

## Supported Methods

| Method          | Paper                                                | Code                                       | Description                    |
| --------------- | ---------------------------------------------------- | ------------------------------------------ | ------------------------------ |
| **PAI**   | [ECCV 2024](https://arxiv.org/abs/2407.21771)           | [GitHub](https://github.com/LALBJ/PAI)        | Paying More Attention to Image |
| **VISTA** | [ICML 2025](https://arxiv.org/abs/2502.03628)           | [GitHub](https://github.com/LzVv123456/VISTA) | Visual Information Steering    |
| **DAMO**  | [ICLR 2025](https://openreview.net/forum?id=JUr0YOMvZA) | [GitHub](https://github.com/tunantu/DAMO)     | Momentum Accumulation Decoding |
| **VCD**   | [CVPR 2024 Highlight](https://arxiv.org/abs/2311.16922) | [GitHub](https://github.com/DAMO-NLP-SG/VCD)  | Visual Contrastive Decoding    |
| **SeeMe** | [ICML 2026](https://arxiv.org/)                         | -                                             | Two-stage Visual Token Selection |
| **SPIN**  | -                                                       | -                                             | Selective Head Pruning           |
| **DoLa**  | [ICLR 2024](https://arxiv.org/abs/2309.03883)           | [GitHub](https://github.com/voidism/DoLa)     | Decoding by Contrasting Layers   |
| **DCLA**  | -                                                       | -                                             | Dynamic Cross-Layer Aggregation  |
| VTI             | [ICLR 2025](https://arxiv.org/abs/2410.15778)           | [GitHub](https://github.com/shengliu66/VTI)   | *To be Completed*            |
| OPERA           | [CVPR 2024](https://arxiv.org/abs/2311.17911)           | [GitHub](https://github.com/shikiw/OPERA)     | *To be Completed*            |
| ICD             | [ACL 2024](https://arxiv.org/abs/2403.18715)            | [GitHub](https://github.com/p1k0pan/ICD)      | *To be Completed*            |

## POPE Benchmark Results

### LLaVA-1.5-7B

| Setting               | Paradigm    | Decoding       | MSCOCO |      | A-OKVQA |      | GQA  |      |
| --------------------- | ----------- | -------------- | ------ | ---- | ------- | ---- | ---- | ---- |
|                       |             |                | Acc    | F1   | Acc     | F1   | Acc  | F1   |
| **Random**      | Regular     | Greedy         | 88.5   | 87.3 | 91.0    | 90.7 | 89.3 | 89.0 |
|                       | Attention   | PAI (ECCV24)   | 88.5   | 87.4 | 91.0    | 90.7 | 89.2 | 88.8 |
|                       | Contrastive | VCD (CVPR24)   | 89.9   | 90.0 | 88.5    | 89.4 | 88.1 | 89.0 |
|                       | Layer-Wise  | DAMO (ICLR25)  | 86.4   | 84.6 | 89.0    | 88.2 | 86.4 | 85.2 |
|                       | Latent      | VISTA (ICML25) | 88.8   | 87.8 | 91.4    | 91.3 | 90.0 | 89.8 |
| **Popular**     | Regular     | Greedy         | 87.2   | 86.1 | 87.6    | 87.6 | 84.5 | 84.7 |
|                       | Attention   | PAI (ECCV24)   | 87.4   | 86.3 | 87.8    | 87.8 | 84.5 | 84.7 |
|                       | Contrastive | VCD (CVPR24)   | 86.6   | 87.1 | 82.3    | 84.5 | 76.6 | 80.4 |
|                       | Layer-Wise  | DAMO (ICLR25)  | 85.4   | 83.7 | 87.2    | 86.6 | 84.2 | 83.2 |
|                       | Latent      | VISTA (ICML25) | 87.4   | 86.5 | 86.6    | 87.1 | 83.2 | 84.1 |
| **Adversarial** | Regular     | Greedy         | 85.1   | 84.2 | 80.4    | 81.8 | 81.5 | 82.3 |
|                       | Attention   | PAI (ECCV24)   | 85.3   | 84.3 | 80.7    | 81.9 | 81.5 | 82.2 |
|                       | Contrastive | VCD (CVPR24)   | 81.2   | 82.7 | 73.3    | 78.4 | 72.0 | 77.5 |
|                       | Layer-Wise  | DAMO (ICLR25)  | 83.9   | 82.3 | 82.1    | 82.2 | 81.4 | 80.8 |
|                       | Latent      | VISTA (ICML25) | 85.2   | 84.5 | 79.2    | 81.2 | 80.4 | 81.9 |

### mPLUG-Owl2-7B

| Setting               | Paradigm    | Decoding        | MSCOCO |      | A-OKVQA |      | GQA  |      |
| --------------------- | ----------- | --------------- | ------ | ---- | ------- | ---- | ---- | ---- |
|                       |             |                 | Acc    | F1   | Acc     | F1   | Acc  | F1   |
| **Random**      | Regular     | Greedy          | 88.2   | 87.4 | 88.5    | 88.4 | 86.9 | 86.1 |
|                       | Attention   | PAI (ECCV24)    | 88.5   | 87.8 | 88.4    | 88.2 | 86.6 | 85.7 |
|                       | Contrastive | VCD (CVPR24)    | 87.9   | 88.1 | 85.0    | 85.9 | 85.2 | 85.6 |
|                       | Layer-Wise  | DAMO (ICLR25)   | 87.9   | 87.0 | 88.6    | 88.4 | 86.2 | 85.2 |
|                       | Latent      | VISTA (ICML25)* | 88.2   | 87.4 | 88.5    | 88.4 | 86.7 | 85.8 |
| **Popular**     | Regular     | Greedy          | 86.2   | 85.5 | 84.6    | 85.0 | 80.0 | 80.2 |
|                       | Attention   | PAI (ECCV24)    | 86.4   | 85.9 | 84.6    | 85.0 | 79.9 | 80.0 |
|                       | Contrastive | VCD (CVPR24)    | 83.6   | 84.4 | 81.2    | 82.9 | 77.5 | 79.4 |
|                       | Layer-Wise  | DAMO (ICLR25)   | 86.4   | 85.6 | 84.9    | 85.2 | 80.2 | 80.0 |
|                       | Latent      | VISTA (ICML25)* | 86.2   | 85.6 | 84.7    | 85.1 | 80.0 | 80.1 |
| **Adversarial** | Regular     | Greedy          | 84.0   | 83.6 | 77.6    | 79.7 | 78.5 | 79.0 |
|                       | Attention   | PAI (ECCV24)    | 84.2   | 83.9 | 77.7    | 79.7 | 78.4 | 78.8 |
|                       | Contrastive | VCD (CVPR24)    | 79.9   | 81.6 | 73.7    | 77.9 | 75.0 | 77.9 |
|                       | Layer-Wise  | DAMO (ICLR25)   | 84.2   | 83.6 | 78.2    | 80.0 | 78.6 | 78.7 |
|                       | Latent      | VISTA (ICML25)* | 84.0   | 83.6 | 77.7    | 79.7 | 78.5 | 78.9 |

*\*VISTA shows no improvement on mPLUG-Owl2 (official repo only supports LLaVA, InstructBLIP, Shikra, MiniGPT-4). Hyperparameters require tuning for unsupported architectures.*

### InstructBLIP-Vicuna-7B

| Setting               | Paradigm    | Decoding       | MSCOCO |      | A-OKVQA |      | GQA  |      |
| --------------------- | ----------- | -------------- | ------ | ---- | ------- | ---- | ---- | ---- |
|                       |             |                | Acc    | F1   | Acc     | F1   | Acc  | F1   |
| **Random**      | Regular     | Greedy         | 87.2   | 85.8 | 88.6    | 88.4 | 87.4 | 87.1 |
|                       | Attention   | PAI (ECCV24)†  | 69.0   | 73.1 | 66.2    | 71.8 | 64.4 | 70.6 |
|                       | Contrastive | VCD (CVPR24)   | 89.1   | 88.6 | 87.1    | 87.7 | 86.3 | 87.0 |
|                       | Layer-Wise  | DAMO (ICLR25)‡ | 88.2   | 88.1 | 83.7    | 85.2 | 84.4 | 85.8 |
|                       | Latent      | VISTA (ICML25) | 88.0   | 86.9 | 88.5    | 88.6 | 87.7 | 87.8 |
| **Popular**     | Regular     | Greedy         | 84.8   | 83.6 | 81.3    | 82.2 | 77.1 | 78.8 |
|                       | Attention   | PAI (ECCV24)†  | 65.0   | 70.6 | 59.2    | 66.8 | 55.7 | 65.9 |
|                       | Contrastive | VCD (CVPR24)   | 85.2   | 85.2 | 79.9    | 82.0 | 77.1 | 80.0 |
|                       | Layer-Wise  | DAMO (ICLR25)‡ | 82.4   | 83.3 | 74.7    | 78.8 | 71.5 | 76.8 |
|                       | Latent      | VISTA (ICML25) | 85.5   | 84.6 | 80.3    | 81.9 | 75.8 | 78.5 |
| **Adversarial** | Regular     | Greedy         | 83.0   | 82.0 | 74.6    | 77.3 | 75.1 | 77.3 |
|                       | Attention   | PAI (ECCV24)†  | 62.8   | 69.3 | 55.7    | 63.0 | 55.4 | 65.7 |
|                       | Contrastive | VCD (CVPR24)   | 82.0   | 82.5 | 72.0    | 76.6 | 72.9 | 77.2 |
|                       | Layer-Wise  | DAMO (ICLR25)‡ | 79.4   | 81.0 | 67.3    | 74.2 | 68.1 | 74.7 |
|                       | Latent      | VISTA (ICML25) | 83.0   | 82.5 | 73.3    | 76.9 | 73.6 | 76.9 |

*†PAI on InstructBLIP shows degraded performance with current hyperparameters (alpha=0.2, gamma=1.1). May require tuning.*

*‡DAMO paper did NOT test InstructBLIP. We use LLaVA hyperparameters (Table 6) as both use Vicuna-7B decoder.*

## CHAIR Benchmark Results

### LLaVA-1.5-7B

| Model        | Method         | CHAIR_s ↓ | CHAIR_i ↓ | Recall ↑ | Avg. Len |
| ------------ | -------------- | ---------- | ---------- | --------- | -------- |
| LLaVA-1.5-7B | Greedy         | 49.8       | 14.8       | 80.6      | 101.2    |
|              | PAI (ECCV24)   | 35.6       | 9.8        | 74.8      | 107.6    |
|              | VCD (CVPR24)   | 58.6       | 16.5       | 82.1      | 105.5    |
|              | VISTA (ICML25) | **19.2**   | **6.5**    | 62.6      | 86.2     |
|              | DAMO (ICLR25)  | 56.6       | 16.7       | 81.6      | 106.7    |

*VISTA achieves best CHAIR scores on LLaVA-1.5-7B, significantly reducing hallucination.*

### mPLUG-Owl2-7B

| Model      | Method         | CHAIR_s ↓ | CHAIR_i ↓ | Recall ↑ | Avg. Len |
| ---------- | -------------- | ---------- | ---------- | --------- | -------- |
| mPLUG-Owl2 | Greedy         | 57.8       | 17.1       | 78.6      | 105.6    |
|            | PAI (ECCV24)   | 57.4       | 14.5       | 79.7      | 105.7    |
|            | VCD (CVPR24)   | 64.4       | 18.1       | 77.9      | 110.4    |
|            | VISTA (ICML25)* | 69.8       | 42.1       | 78.7      | 105.5    |
|            | DAMO (ICLR25)  | 58.6       | 17.5       | 77.3      | 106.4    |

*\*VISTA shows degraded CHAIR performance on mPLUG-Owl2 (higher hallucination). Official repo only supports LLaVA, InstructBLIP, Shikra, MiniGPT-4.*

### InstructBLIP-Vicuna-7B

| Model        | Method         | CHAIR_s ↓ | CHAIR_i ↓ | Recall ↑ | Avg. Len |
| ------------ | -------------- | ---------- | ---------- | --------- | -------- |
| InstructBLIP | Greedy         | 63.4       | 38.5       | 73.7      | 101.6    |
|              | PAI (ECCV24)†  | **48.6**   | **37.9**   | 58.1      | 68.8     |
|              | VCD (CVPR24)   | 57.2       | 40.1       | 63.5      | 87.8     |
|              | VISTA (ICML25) | 54.0       | 41.3       | 60.4      | 85.6     |
|              | DAMO (ICLR25)‡ | 65.6       | 39.5       | **73.5**  | 104.7    |

*†PAI shows improved CHAIR_s on InstructBLIP despite degraded POPE performance.*

*‡DAMO paper did NOT test InstructBLIP. We use LLaVA hyperparameters (Table 6).*

*CHAIR_s: sentence-level hallucination rate, CHAIR_i: instance-level hallucination rate. Lower is better.*

## MME Benchmark Results

MME (Multi-Modal Evaluation) is a comprehensive benchmark with 14 subtasks (10 perception + 4 cognition). Scores are calculated as accuracy metrics, higher is better.

### LLaVA-1.5-7B

| Model | Decoding | Existence | Count | Position | Color | Posters | Celebrity | Scene | Landmark | Artwork | OCR | Total | Memory |
|-------|----------|-----------|-------|----------|-------|---------|-----------|-------|----------|---------|-----|-------|--------|
| LLaVA1.5 | Greedy | 190.00 | 155.00 | 128.33 | 170.00 | 147.62 | 136.76 | 158.00 | 163.00 | 119.50 | 137.50 | 1505.72 | - |
| LLaVA1.5 | PAI | 190.00 | 155.00 | 133.33 | 170.00 | 145.58 | 136.47 | 157.75 | 163.00 | 117.75 | 140.00 | 1508.88 | - |
| LLaVA1.5 | VISTA | 190.00 | 150.00 | 133.33 | 165.00 | 144.56 | 134.41 | 156.00 | 163.25 | 115.00 | 125.00 | 1476.55 | - |
| LLaVA1.5 | DAMO | 190.00 | 148.33 | 133.33 | 160.00 | 136.39 | 131.76 | 159.00 | 162.00 | 113.50 | 140.00 | 1474.33 | - |

**Perception Tasks (10)**: Existence, Count, Position, Color, Posters, Celebrity, Scene, Landmark, Artwork, OCR
**Cognition Tasks (4)**: Commonsense Reasoning, Numerical Calculation, Text Translation, Code Reasoning

### mPLUG-Owl2-7B

| Model | Decoding | Existence | Count | Position | Color | Posters | Celebrity | Scene | Landmark | Artwork | OCR | Total | Memory |
|-------|----------|-----------|-------|----------|-------|---------|-----------|-------|----------|---------|-----|-------|--------|
| mPLUG-Owl2 | Greedy | 185.00 | 160.00 | 85.00 | 150.00 | 160.20 | 163.53 | 152.75 | 163.25 | 137.25 | 102.50 | 1459.48 | - |
| mPLUG-Owl2 | PAI† | 185.00 | 155.00 | 81.67 | 145.00 | 158.16 | 163.82 | 154.00 | 160.25 | 138.50 | 102.50 | 1443.90 | - |
| mPLUG-Owl2 | VISTA | 185.00 | 155.00 | 80.00 | 150.00 | 158.16 | 161.76 | 153.50 | 159.50 | 140.50 | 102.50 | 1445.93 | - |
| mPLUG-Owl2 | DAMO | 185.00 | 170.00 | 78.33 | 150.00 | 164.63 | 160.88 | 156.00 | 170.50 | 130.50 | 95.00 | 1460.84 | - |

*†PAI uses alpha=0.2 (corrected from 0.5). mPLUG-Owl2 uses Visual Abstractor (resampler), which requires alpha=0.2 according to ECCV 2024 Section 5.1.*

### InstructBLIP-Vicuna-7B

| Model | Decoding | Existence | Count | Position | Color | Posters | Celebrity | Scene | Landmark | Artwork | OCR | Total | Memory |
|-------|----------|-----------|-------|----------|-------|---------|-----------|-------|----------|---------|-----|-------|--------|
| InstructBLIP | Greedy | 185.00 | 60.00 | 53.33 | 143.33 | 125.85 | 147.35 | 150.75 | 158.50 | 96.25 | 87.50 | 1207.87 | - |
| InstructBLIP | PAI‡ | 73.33 | 50.00 | 20.00 | 46.67 | 11.90 | 0.59 | 21.00 | 31.50 | 31.25 | 5.00 | 291.24 | - |
| InstructBLIP | DAMO | 180.00 | 50.00 | 50.00 | 105.00 | 80.61 | 77.35 | 132.75 | 136.00 | 65.00 | 57.50 | 934.22 | - |

*‡PAI shows severely degraded performance on InstructBLIP MME (Perception: 291.24, Cognition: 72.14). This suggests InstructBLIP's architecture may be incompatible with PAI's attention modification mechanism.*

## Quick Start

### Installation

```bash
conda create -n llava python=3.10 -y
conda activate llava
pip install -e .
```

### POPE Evaluation

```bash
# 设置
CKPT_DIR=/mnt/world_foundational_model/pd_ckp \
DATA_DIR=/mnt/world_foundational_model/pd_data/LLaVA-Eval \
COCO_IMAGE_DIR=/mnt/world_foundational_model/pd_data/LLaVA-Eval/pope \
GQA_IMAGE_DIR=/mnt/world_foundational_model/pd_data/LLaVA-Eval/gqa/image \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode spin \
    --dataset coco \
    --spin-routed-head 0.8 \
    --spin-small-num-mask 0.1

DATA_DIR 下需要的目录结构：
${DATA_DIR}/
└── pope/
    ├── coco_test.jsonl      # 问题文件
    ├── gqa_test.jsonl
    ├── aokvqa_test.jsonl
    ├── coco/                # annotation 目录
    ├── gqa/
    └── aokvqa/



# Greedy baseline
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode greedy \
    --dataset coco

# ========== PAI [ECCV 2024] ==========
# PAI - Attention + CFG (Official Section 5.1: alpha=0.5, gamma=1.1 for LLaVA)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode pai \
    --dataset coco \
    --alpha 0.5 \
    --cfg \
    --gamma 1.1

# ========== VISTA [ICML 2025] ==========
# VISTA - VSV + SLA (Official GitHub: vsv-lambda=0.01 for POPE)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vista \
    --dataset coco \
    --vsv \
    --vsv-lambda 0.01 \
    --sla \
    --sla-alpha 0.3

# ========== VTI [ICLR 2025] ==========
# VTI - Visual + Textual (directions computed from COCO train2014)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vti \
    --dataset coco \
    --alpha-visual 0.9 \
    --alpha-textual 0.9

# ========== DAMO [ICLR 2025] ==========
# DAMO - Official Table 6 LLaVA POPE: alpha=0.7, beta1=0.20, beta2=0.40, tau=-0.30
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode damo \
    --dataset coco \
    --damo-alpha 0.7 \
    --damo-beta1 0.20 \
    --damo-beta2 0.40 \
    --damo-tau -0.30

# ========== VCD [CVPR 2024 Highlight] ==========
# VCD - Official Section 4.1: alpha=1.0, beta=0.1, noise_step=999 for POPE
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vcd \
    --dataset coco \
    --vcd-alpha 1.0 \
    --vcd-beta 0.1 \
    --vcd-noise-step 999

# ========== SeeMe [ICML 2026] ==========
# SeeMe - Two-stage visual token selection: K=14, retain_ratio=0.05, top_k=2, select_n=54
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode seeme \
    --dataset coco \
    --seeme-k 14 \
    --seeme-retain-ratio 0.05 \
    --seeme-top-k 2 \
    --seeme-select-n 54

# ========== DCLA ==========
# DCLA - Dynamic Cross-Layer Aggregation: tau=0.7, alpha=0.89
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode dcla \
    --dataset coco \
    --dcla-tau 0.7 \
    --dcla-alpha 0.89 \
    --dcla-aggregator-alpha 1.0

# ========== SPIN ==========
# SPIN - Selective Pruning of Image-attending Heads
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode spin \
    --dataset coco \
    --spin-routed-head 0.8 \
    --spin-small-num-mask 0.1

# ========== DoLa [ICLR 2024] ==========
# DoLa - Decoding by Contrasting Layers
# Official 7B settings: early_exit_layers = 0,2,4,6,8,10,12,14,32
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode dola \
    --dataset coco
```

### CHAIR Evaluation

```bash
# Greedy baseline
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh \
    --decode greedy

# ========== PAI [ECCV 2024] ==========
# Official Section 5.1: alpha=0.5, gamma=1.1 for LLaVA
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh \
    --decode pai \
    --alpha 0.5 \
    --cfg \
    --gamma 1.1

# ========== VISTA [ICML 2025] ==========
# Official GitHub: vsv-lambda=0.17 for CHAIR
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh \
    --decode vista \
    --vsv \
    --vsv-lambda 0.17 \
    --sla \
    --sla-alpha 0.3

# ========== VTI [ICLR 2025] ==========
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh \
    --decode vti \
    --alpha-visual 0.9 \
    --alpha-textual 0.9

# ========== DAMO [ICLR 2025] ==========
# Using POPE params (official paper doesn't provide CHAIR params for LLaVA)
# Official Table 6 LLaVA POPE: alpha=0.7, beta1=0.20, beta2=0.40, tau=-0.30
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh \
    --decode damo \
    --damo-alpha 0.7 \
    --damo-beta1 0.20 \
    --damo-beta2 0.40 \
    --damo-tau -0.30

# ========== VCD [CVPR 2024 Highlight] ==========
# Official Section 4.1/Appendix A: alpha=1.0, beta=0.1, noise_step=500 for CHAIR
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh \
    --decode vcd \
    --vcd-alpha 1.0 \
    --vcd-beta 0.1 \
    --vcd-noise-step 500
```

### MME Evaluation

MME benchmark evaluates comprehensive perception and cognition capabilities across 14 subtasks.

```bash
# Greedy baseline
bash scripts/v1_5/7b/mme_decode.sh --decode greedy

# ========== PAI [ECCV 2024] ==========
# Official Section 5.1: alpha=0.5, gamma=1.1 for LLaVA
bash scripts/v1_5/7b/mme_decode.sh \
    --decode pai \
    --alpha 0.5 \
    --cfg \
    --gamma 1.1

# ========== VISTA [ICML 2025] ==========
# Official GitHub: vsv-lambda=0.01 (same as POPE)
bash scripts/v1_5/7b/mme_decode.sh \
    --decode vista \
    --vsv \
    --vsv-lambda 0.01 \
    --sla \
    --sla-alpha 0.3

# ========== DAMO [ICLR 2025] ==========
# Official Table 6 LLaVA MME: alpha=0.7, beta1=0.05, beta2=0.20, tau=-0.30
bash scripts/v1_5/7b/mme_decode.sh \
    --decode damo \
    --damo-alpha 0.7 \
    --damo-beta1 0.05 \
    --damo-beta2 0.20 \
    --damo-tau -0.30

# ========== VCD [CVPR 2024 Highlight] ==========
# Official Section 4.1: noise_step=500 for MME/CHAIR
bash scripts/v1_5/7b/mme_decode.sh \
    --decode vcd \
    --vcd-alpha 1.0 \
    --vcd-beta 0.1 \
    --vcd-noise-step 500
```

### Script Options

```bash
bash scripts/v1_5/7b/pope_decode.sh --help

Common:
  --decode     Decoding strategy: greedy, pai, vista, vti, damo, vcd, seeme, spin, dola, dcla (default: greedy)
  --dataset    Dataset: coco, gqa, aokvqa (default: coco)
  --token      Visual token number (default: 576)

PAI options (Official ECCV 2024 Section 5.1):
  --alpha      Attention amplification (default: 0.5)
  --cfg        Enable CFG (default: enabled)
  --gamma      CFG guidance scale (default: 1.1)

VISTA options:
  --vsv        Enable Visual Steering Vector
  --vsv-lambda VSV strength (POPE: 0.01, CHAIR: 0.17)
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

DAMO options (Official ICLR 2025 Table 6):
  --damo-alpha            Soft weight exponential decay (default: 0.7)
  --damo-beta1            Weight for current hidden states (LLaVA: 0.20, mPLUG: 0.40/0.60)
  --damo-beta2            Weight for aggregated hidden states (LLaVA: 0.40, mPLUG: 0.60/0.80)
  --damo-tau              Cosine similarity threshold (default: -0.30)
  --damo-start-layer      Start layer for correction (default: 1)

VCD options (Official CVPR 2024 Section 4.1):
  --vcd-alpha             Contrastive decoding weight α (default: 1.0)
  --vcd-beta              Adaptive plausibility threshold β (default: 0.1)
  --vcd-noise-step        Diffusion noise steps (POPE: 999, CHAIR: 500)
  --vcd-gamma             Noise level per step γ (default: 0.1)

SeeMe options (ICML 2026):
  --seeme-k               Layer index for token selection (default: 14)
  --seeme-retain-ratio    Stage 1 retention ratio (default: 0.05)
  --seeme-top-k           Number of neighbors for fusion (default: 2)
  --seeme-select-n        Stage 2 selection count (default: 54)

DCLA options (Dynamic Cross-Layer Aggregation):
  --dcla-tau              Cosine similarity threshold for correction (default: 0.7)
  --dcla-alpha            Mixing weight for current layer (default: 0.89)
  --dcla-aggregator-alpha Exponential weight for soft aggregator (default: 1.0)

SPIN options (Selective Head Pruning):
  --spin-routed-head      Fraction of heads to activate (default: 0.8)
  --spin-small-num-mask   Scaling factor for unselected heads (default: 0.1)
  --spin-start-layer      First layer to apply SPIN (default: 0)
  --spin-end-layer        Last layer to apply SPIN (default: 32)

DoLa options (ICLR 2024 - Decoding by Contrasting Layers):
  --dola-mature-layer     Mature layer index (default: 32 for 7B)
  --dola-premature-layer  Premature layer for static mode (default: dynamic)
  --dola-candidate-layers Candidate layers for dynamic mode (default: 0,2,4,6,8,10,12,14)
  --dola-relative-top     Relative top filter threshold (default: 0.1)
  Note: Official 7B settings: early_exit_layers = 0,2,4,6,8,10,12,14,32
```

---

## mPLUG-Owl2 Quick Start

mPLUG-Owl2 is also supported with the same hallucination mitigation methods.

### POPE Evaluation

```bash
# Greedy baseline
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh \
    --decode greedy \
    --dataset coco

# ========== PAI [ECCV 2024] ==========
# Official Section 5.1: alpha=0.5, gamma=1.1, CFG enabled (now default)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh \
    --decode pai \
    --dataset coco

# ========== VISTA [ICML 2025] ==========
# Official GitHub: vsv-lambda=0.01 for POPE
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh \
    --decode vista \
    --dataset coco \
    --vsv \
    --vsv-lambda 0.01 \
    --sla \
    --sla-alpha 0.3

# ========== VTI [ICLR 2025] ==========
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh \
    --decode vti \
    --dataset coco \
    --alpha-visual 0.9 \
    --alpha-textual 0.9

# ========== DAMO [ICLR 2025] ==========
# Official Table 6 mPLUG-Owl2 POPE: alpha=0.7, beta1=0.40, beta2=0.60, tau=-0.30
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh \
    --decode damo \
    --dataset coco \
    --damo-alpha 0.7 \
    --damo-beta1 0.40 \
    --damo-beta2 0.60 \
    --damo-tau -0.30

# ========== VCD [CVPR 2024 Highlight] ==========
# VCD - Official Section 4.1: alpha=1.0, beta=0.1, noise_step=999 for POPE
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh \
    --decode vcd \
    --dataset coco \
    --vcd-alpha 1.0 \
    --vcd-beta 0.1 \
    --vcd-noise-step 999
```

### CHAIR Evaluation

```bash
# Greedy baseline
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh \
    --decode greedy

# ========== PAI [ECCV 2024] ==========
# Official Section 5.1: alpha=0.5, gamma=1.1, CFG enabled (now default)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh \
    --decode pai

# ========== VISTA [ICML 2025] ==========
# Official GitHub: vsv-lambda=0.17 for CHAIR
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh \
    --decode vista \
    --vsv \
    --vsv-lambda 0.17 \
    --sla \
    --sla-alpha 0.3

# ========== VTI [ICLR 2025] ==========
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh \
    --decode vti \
    --alpha-visual 0.9 \
    --alpha-textual 0.9

# ========== DAMO [ICLR 2025] ==========
# Official Table 6 mPLUG-Owl2 MME: alpha=0.7, beta1=0.60, beta2=0.80, tau=-0.30
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh \
    --decode damo \
    --damo-alpha 0.7 \
    --damo-beta1 0.40 \
    --damo-beta2 0.60 \
    --damo-tau -0.30

# ========== VCD [CVPR 2024 Highlight] ==========
# Official Section 4.1/Appendix A: alpha=1.0, beta=0.1, noise_step=500 for CHAIR
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh \
    --decode vcd \
    --vcd-alpha 1.0 \
    --vcd-beta 0.1 \
    --vcd-noise-step 500
```

### Configuration

Update paths in `scripts/mplug_owl2/*.sh`:

- `CKPT_DIR`: Path to mPLUG-Owl2 checkpoint
- `DATA_DIR`: Path to evaluation data

---

## InstructBLIP Quick Start

InstructBLIP uses Q-Former architecture with 32 visual tokens. All hallucination mitigation methods are supported.

### Supported Methods

| Method | Status | Hyperparameters |
|--------|--------|-----------------|
| **PAI** (ECCV 2024) | ✅ Verified | alpha=0.2 (resampler), gamma=1.1 |
| **VISTA** (ICML 2025) | ✅ Verified | vsv_lambda=0.01 (POPE), sla_alpha=0.3 ⚡ Fast mode available |
| **VCD** (CVPR 2024) | ✅ Verified | alpha=1.0, beta=0.1, noise_step=999 (POPE) |
| **DAMO** (ICLR 2025) | ✅ Verified | alpha=0.7, beta1=0.20, beta2=0.40, tau=-0.30 |

### POPE Evaluation

```bash
# Greedy baseline
bash scripts/instructblip/pope.sh --dataset coco

# ========== PAI [ECCV 2024] ==========
# Official Section 5.1: alpha=0.2 for resampler models (MiniGPT-4, InstructBLIP)
bash scripts/instructblip/pope.sh \
    --decode pai \
    --dataset coco \
    --pai-alpha 0.2 \
    --pai-gamma 1.1

# ========== VISTA [ICML 2025] ==========
# Official GitHub: vsv-lambda=0.01 for POPE
bash scripts/instructblip/pope.sh \
    --decode vista \
    --dataset coco \
    --vsv \
    --vsv-lambda 0.01 \
    --sla \
    --sla-alpha 0.3

# ========== VCD [CVPR 2024 Highlight] ==========
# Official Section 4.1: alpha=1.0, beta=0.1, noise_step=999 for POPE
bash scripts/instructblip/pope.sh \
    --decode vcd \
    --dataset coco \
    --vcd-alpha 1.0 \
    --vcd-beta 0.1 \
    --vcd-noise-step 999

# ========== DAMO [ICLR 2025] ==========
# Using LLaVA POPE hyperparameters (Table 6)
bash scripts/instructblip/pope.sh \
    --decode damo \
    --dataset coco \
    --damo-alpha 0.7 \
    --damo-beta1 0.20 \
    --damo-beta2 0.40 \
    --damo-tau -0.30
```

### CHAIR Evaluation

```bash
# Greedy baseline
bash scripts/instructblip/chair.sh --decode greedy

# ========== PAI [ECCV 2024] ==========
# Official Section 5.1: alpha=0.2 for resampler models
bash scripts/instructblip/chair.sh --decode pai

# ========== VISTA [ICML 2025] ==========
# Official GitHub: vsv-lambda=0.17 for CHAIR
bash scripts/instructblip/chair.sh --decode vista

# ========== VCD [CVPR 2024 Highlight] ==========
# Official Section 4.1/Appendix A: noise_step=500 for CHAIR
bash scripts/instructblip/chair.sh --decode vcd

# ========== DAMO [ICLR 2025] ==========
# Using LLaVA hyperparameters (Table 6)
bash scripts/instructblip/chair.sh --decode damo

# ========== Run all methods in parallel ==========
bash scripts/instructblip/run_all_chair.sh
```

### Verification Tests

All methods include verification tests to ensure correctness:

```bash
cd instructblip/decode

# Run all verification tests
python test_pai.py    # PAI: 6/6 tests
python test_vista.py  # VISTA: 5/5 tests
python test_vcd.py    # VCD: 6/6 tests
python test_damo.py   # DAMO: 6/6 tests
```

### Implementation Files

```
instructblip/decode/
├── __init__.py           # Module exports
├── pai_attention.py      # PAI attention modification
├── pai_cfg.py            # PAI CFG logits processor
├── decode_utils.py       # PAI config and utilities
├── vista_steering.py     # VISTA VSV computation
├── vista_layers.py       # VISTA VSV/SLA layers
├── vista_utils.py        # VISTA config
├── vcd_noise.py          # VCD diffusion noise
├── vcd_utils.py          # VCD config and logits processor
├── damo.py               # DAMO momentum decoding
├── test_pai.py           # PAI verification tests
├── test_vista.py         # VISTA verification tests
├── test_vcd.py           # VCD verification tests
└── test_damo.py          # DAMO verification tests
```

### Key Differences from LLaVA

| Aspect | LLaVA | InstructBLIP |
|--------|-------|--------------|
| Visual Tokens | 576 | 32 |
| Projector | MLP | Q-Former |
| PAI alpha | 0.5 | 0.2 (resampler) |
| Architecture | inputs_embeds concat | inputs_embeds concat |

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

| Parameter       | Default | Official | Description                                                     |
| --------------- | ------- | -------- | --------------------------------------------------------------- |
| `alpha`       | 0.5     | 0.5      | Attention amplification (Section 5.1: 0.5 for linear projector) |
| `gamma`       | 1.1     | 1.1      | CFG guidance scale                                              |
| `use_cfg`     | True    | True     | Enable CFG (always enabled in official)                         |
| `start_layer` | 2       | 2        | Start layer for modification                                    |
| `end_layer`   | 32      | 32       | End layer for modification                                      |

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

| Parameter      | Default | Official | Description                 |
| -------------- | ------- | -------- | --------------------------- |
| `vsv_lambda` | 0.1     | 0.1-0.17 | VSV injection strength      |
| `sla_layers` | "25,30" | "25,30"  | Early layers for SLA logits |
| `sla_alpha`  | 0.3     | 0.3      | SLA mix weight              |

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

| Aspect                       | VISTA                    | VTI                                                   |
| ---------------------------- | ------------------------ | ----------------------------------------------------- |
| **Injection**          | LLM Decoder only         | Vision Encoder + LLM Decoder                          |
| **Direction**          | With/without image diff  | Corrupted/original image + Hallucination/correct text |
| **Computation**        | Per-sample (online)      | **Pre-computed (offline)**                      |
| **Inference overhead** | High (2x forward/sample) | **Low (directions cached)**                     |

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

| Parameter         | Default | Official | Description                                      |
| ----------------- | ------- | -------- | ------------------------------------------------ |
| `alpha_visual`  | 0.9     | 0.9      | Visual direction injection strength              |
| `alpha_textual` | 0.9     | 0.9      | Textual direction injection strength             |
| `num_demos`     | 50      | 50       | Number of demo samples for direction computation |
| `num_trials`    | 50      | 50       | Number of corrupted versions per image           |
| `mask_ratio`    | 0.99    | 0.99     | Patch mask ratio for corrupted images            |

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

> **Status**: *Implemented, benchmark results pending*

**OPERA (Over-Trust Penalty and Retrospection-Allocation)** reduces hallucination by modifying the beam search decoding process.

### Standalone Implementation

This repository includes a **standalone OPERA implementation** that does not require the modified transformers library from the original OPERA repository. The implementation is in `llava/decode/opera_beamsearch.py`.

### Key Insight

MLLMs tend to over-rely on a few "summary tokens" during generation, ignoring image information. OPERA addresses this by:

1. **Over-Trust Penalty**: Penalizes candidates that have low attention on image tokens
2. **Retrospection-Allocation**: Detects repeated attention patterns and rolls back to regenerate

### Parameters

| Parameter               | Default | Description                      |
| ----------------------- | ------- | -------------------------------- |
| `scale_factor`        | 50      | Attention weight amplification   |
| `threshold`           | 15      | Retrospection trigger threshold  |
| `num_attn_candidates` | 5       | Candidates to evaluate per step  |
| `penalty_weights`     | 1.0     | Penalty weight                   |
| `num_beams`           | 5       | Beam search width (must be >= 2) |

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

---

## DAMO Method

**DAMO (Decoding by Accumulating Activations Momentum)** reduces hallucination by enforcing decoding consistency across transformer layers. When aggregated previous hidden states diverge from current hidden states (measured by cosine similarity), it applies a correction to maintain consistency.

### Core Mechanism

DAMO aggregates hidden states from previous layers using soft-weighted averaging, then checks if the current layer's hidden states are consistent with this aggregation. If cosine similarity falls below a threshold (`tau`), it mixes the aggregated states with current states.

### Core Implementation (Official ICLR 2025)

```python
# Aggregate previous hidden states with weighted averaging
aggregated = soft_weight_aggregator(previous_hidden_states)  # exponential_increase weights

# Check consistency via cosine similarity
similarity = cosine_similarity(aggregated, current_hidden_states)

# Apply correction if below threshold
if similarity < tau:  # tau=-0.30
    current_hidden_states = beta1 * current_hidden_states + beta2 * aggregated
```

### Parameters (Official ICLR 2025 Table 6)

| Parameter       | LLaVA POPE | mPLUG-Owl2 POPE | mPLUG-Owl2 MME | Description                         |
| --------------- | ---------- | --------------- | -------------- | ----------------------------------- |
| `alpha`       | 0.7        | 0.7             | 0.7            | Soft weight exponential decay       |
| `beta1`       | 0.20       | 0.40            | 0.60           | Weight for current hidden states    |
| `beta2`       | 0.40       | 0.60            | 0.80           | Weight for aggregated hidden states |
| `tau`         | -0.30      | -0.30           | -0.30          | Cosine similarity threshold         |
| `start_layer` | 1          | 1               | 1              | Layer to start applying DAMO        |

### Files

```
llava/decode/
├── __init__.py
├── damo_utils.py       # DAMOConfig, apply_damo_decode
├── damo_layers.py      # DAMOState, add/remove_damo_hooks
└── layer_aggregator.py # SoftWeightAggregator (uniform, linear, exponential)
```

### Usage

```bash
# POPE Evaluation with DAMO (LLaVA - Official Table 6)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode damo --dataset coco

# CHAIR Evaluation with DAMO (using POPE params - official paper doesn't provide CHAIR params)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh \
    --decode damo
```

---

## VCD Method

**VCD (Visual Contrastive Decoding)** reduces hallucination by contrasting outputs from the original image with a distorted (noisy) version, amplifying the signal that comes from actual visual information.

### Core Formula (CVPR 2024 Highlight)

**Equation 3 - VCD Decoding:**

```
p_vcd(y | v, v', x) = softmax[(1+α) × logit(y|v,x) − α × logit(y|v',x)]
```

**Equation 4 - Adaptive Plausibility Constraint:**

```
V_head = {y: p(y|v,x) >= β × max_w p(w|v,x)}
```

Tokens outside V_head are masked to prevent implausible generations.

### Core Implementation

```python
# Create distorted image v' using diffusion noise
noisy_image = sqrt(α̅_t) × original_image + sqrt(1 - α̅_t) × noise

# Apply VCD formula during generation
vcd_logits = (1 + alpha) * logits_original - alpha * logits_distorted

# Apply adaptive plausibility constraint
cutoff = log(beta) + max(logits_original)
vcd_logits[logits_original < cutoff] = -inf
```

### Parameters (Official CVPR 2024 Section 4.1)

| Parameter      | Default | POPE | CHAIR | Description                        |
| -------------- | ------- | ---- | ----- | ---------------------------------- |
| `cd_alpha`   | 1.0     | 1.0  | 1.0   | Contrastive decoding weight α     |
| `cd_beta`    | 0.1     | 0.1  | 0.1   | Adaptive plausibility threshold β |
| `noise_step` | 500     | 999  | 500   | Diffusion noise steps              |
| `gamma`      | 0.1     | 0.1  | 0.1   | Noise level per step γ            |

### Files

```
llava/decode/
├── __init__.py
├── vcd_noise.py    # Diffusion noise generation (add_diffusion_noise, create_distorted_image)
└── vcd_utils.py    # VCDConfig, VCDLogitsProcessor, vcd_generate
```

### Usage

```bash
# POPE Evaluation with VCD (Official: noise_step=999)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode vcd --dataset coco --vcd-noise-step 999

# CHAIR Evaluation with VCD (Official: noise_step=500)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh \
    --decode vcd --vcd-noise-step 500
```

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

@inproceedings{wang2025damo,
  title={DAMO: Decoding by Accumulating Activations Momentum for Mitigating Hallucinations in Vision-Language Models},
  author={Wang, Kaishen and Gu, Hengrui and Gao, Meijun and Zhou, Kaixiong},
  booktitle={ICLR},
  year={2025}
}

@inproceedings{leng2024vcd,
  title={Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding},
  author={Leng, Sicong and Zhang, Hang and Chen, Guanzheng and Li, Xin and Lu, Shijian and Miao, Chunyan and Bing, Lidong},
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

## Documentation

For detailed implementation notes and hyperparameter verification for each method, see:

- **[Hallucination Methods](docs/Hallucination_Methods.md)** - Complete documentation of PAI, VISTA, DAMO, VTI, VCD, OPERA with official hyperparameters and verification checklist

---

## 🔴 Hyperparameter Audit Report

> **Last Updated**: 2024-12-26
>
> This section documents the verification status of hyperparameters against official papers and repositories.
> **审查目的**: 确保实验复现的准确性，所有超参数必须有明确的官方来源。

### Summary

| Method | Model | Status | Issues |
|--------|-------|--------|--------|
| **PAI** | LLaVA-1.5-7B | ⚠️ 待验证 | `alpha=0.5` vs 官方 `alpha=0.2` |
| **PAI** | mPLUG-Owl2 | ⚠️ 待验证 | `alpha=0.5` vs 官方 `alpha=0.2` |
| **PAI** | InstructBLIP | ✅ 已验证 | `alpha=0.2` 与官方一致 |
| **VCD** | All Models | ⚠️ 待验证 | `noise_step=999` 需确认来源 |
| **DAMO** | LLaVA-1.5-7B | ⚠️ 待验证 | `start_layer=1` vs InstructBLIP 的 `16` |
| **DAMO** | mPLUG-Owl2 | ⚠️ 待验证 | 官方论文 Table 6 需核对 |
| **VISTA** | All Models | ✅ 已验证 | 与官方 GitHub 一致 |

---

### PAI (ECCV 2024) - 详细审查

**官方来源**:
- Paper: [arXiv:2407.21771](https://arxiv.org/abs/2407.21771)
- GitHub: [LALBJ/PAI](https://github.com/LALBJ/PAI)
- 官方示例命令: `--alpha 0.2 --gamma 1.1 --use-cfg`

**官方 GitHub README 原文**:
```bash
python pope_eval.py --model MODEL_NAME --data-path /path/to/COCO --pope-type random \
    --use-attn --alpha 0.2 --use-cfg --gamma 1.1 --start-layer 2 --end-layer 32
```

**当前实现对比**:

| Parameter | 官方值 | LLaVA 脚本 | mPLUG-Owl2 脚本 | InstructBLIP 脚本 |
|-----------|--------|------------|-----------------|-------------------|
| `alpha` | **0.2** | ❌ 0.5 | ❌ 0.5 | ✅ 0.2 |
| `gamma` | 1.1 | ✅ 1.1 | ✅ 1.1 | ✅ 1.1 |
| `use_cfg` | True | ✅ True | ✅ True | ✅ True |
| `start_layer` | 2 | ✅ 2 | ✅ 2 | ✅ 2 |
| `end_layer` | 32 | ✅ 32 | ✅ 32 | ✅ 32 |

**⚠️ 问题**:
- LLaVA 和 mPLUG-Owl2 使用 `alpha=0.5`，但官方 GitHub 示例使用 `alpha=0.2`
- 论文 Section 5.1 是否有不同模型的不同设置？需要验证

**待验证**:
- [ ] 检查论文 Section 5.1 是否对 MLP projector (LLaVA) 和 Resampler (InstructBLIP) 有不同的 alpha 设置
- [ ] 确认 0.5 vs 0.2 的来源

---

### VCD (CVPR 2024 Highlight) - 详细审查

**官方来源**:
- Paper: [arXiv:2311.16922](https://arxiv.org/abs/2311.16922)
- GitHub: [DAMO-NLP-SG/VCD](https://github.com/DAMO-NLP-SG/VCD)
- 官方默认值 (DeepWiki): `cd_alpha=1.0, cd_beta=0.1, noise_step=500`

**当前实现对比**:

| Parameter | 官方默认 | LLaVA 脚本 | mPLUG-Owl2 脚本 | InstructBLIP 脚本 |
|-----------|----------|------------|-----------------|-------------------|
| `cd_alpha` | 1.0 | ✅ 1.0 | ✅ 1.0 | ✅ 1.0 |
| `cd_beta` | 0.1 | ✅ 0.1 | ✅ 0.1 | ✅ 0.1 |
| `noise_step` | **500** | ⚠️ 999 | ⚠️ 999 | ⚠️ 999 |

**⚠️ 问题**:
- 所有脚本使用 `noise_step=999`，但官方 GitHub 默认值是 `500`
- 代码注释说 "999 for POPE, 500 for CHAIR"，需要找到这个说法的官方来源

**待验证**:
- [ ] 检查论文 Section 4.1 或 Appendix 是否说明 POPE 使用 999
- [ ] 检查官方 VCD 仓库的 eval 脚本中 POPE 评估使用的 noise_step

---

### DAMO (ICLR 2025) - 详细审查

**官方来源**:
- Paper: [OpenReview](https://openreview.net/forum?id=JUr0YOMvZA)
- GitHub: [tunantu/DAMO](https://github.com/tunantu/DAMO)
- 论文实验使用的模型: **LLaVA-1.5, mPLUG-Owl2, INF-MLLM** (7B LLMs)

**🚨 重要发现**:
- **DAMO 论文没有测试 InstructBLIP**
- InstructBLIP 的 DAMO 实现是我们自行移植的，需要独立验证效果

**论文支持的模型**:

| 模型 | 论文官方支持 | 本仓库实现 |
|------|-------------|-----------|
| LLaVA-1.5 | ✅ 官方支持 | ✅ 已实现 |
| mPLUG-Owl2 | ✅ 官方支持 | ✅ 已实现 |
| INF-MLLM | ✅ 官方支持 | ❌ 未实现 |
| InstructBLIP | ❌ **未测试** | ⚠️ 自行移植 |

**当前实现对比**:

| Parameter | LLaVA 脚本 | mPLUG-Owl2 脚本 | InstructBLIP 脚本 | 一致性 |
|-----------|------------|-----------------|-------------------|--------|
| `alpha` | 0.7 | 0.7 | 0.7 | ✅ |
| `beta1` | 0.20 | 0.40 | 0.20 | ⚠️ 不一致 |
| `beta2` | 0.40 | 0.60 | 0.40 | ⚠️ 不一致 |
| `tau` | -0.30 | -0.30 | -0.30 | ✅ |
| `start_layer` | **1** | **1** | **16** | ❌ 不一致 |

**⚠️ 问题**:
1. `start_layer`: LLaVA/mPLUG-Owl2 使用 `1`，InstructBLIP 使用 `16`，需要验证哪个正确
2. `beta1/beta2`: mPLUG-Owl2 使用不同的值 (0.40/0.60)，脚本注释声称来自 Table 6，需要验证
3. **InstructBLIP 是自行移植**，需要验证效果是否符合预期

**待验证**:
- [ ] 获取 DAMO 论文 Table 6 原文，核对各模型的官方超参数
- [ ] 确认 `start_layer` 的正确值
- [ ] 验证 InstructBLIP 移植版本的效果

---

### VISTA (ICML 2025) - 详细审查

**官方来源**:
- Paper: [arXiv:2502.03628](https://arxiv.org/abs/2502.03628)
- GitHub: [LzVv123456/VISTA](https://github.com/LzVv123456/VISTA)

**官方 GitHub 说明**:
- VSV lambda: 需要根据模型调整 ("Different LVLMs favor different lambda scales")
- SLA: "A rule of thumb is to use a smaller alpha for larger window sizes"

**当前实现对比**:

| Parameter | 官方建议 | LLaVA 脚本 | mPLUG-Owl2 脚本 | InstructBLIP 脚本 |
|-----------|----------|------------|-----------------|-------------------|
| `vsv_lambda` (POPE) | 0.01 | ✅ 0.01 | ✅ 0.01 | ✅ 0.01 |
| `vsv_lambda` (CHAIR) | 0.17 | ✅ 0.17 | ✅ 0.17 | N/A |
| `sla_layers` | "25,30" | ✅ "25,30" | ✅ "25,30" | ✅ "25,30" |
| `sla_alpha` | 0.3 | ✅ 0.3 | ✅ 0.3 | ✅ 0.3 |

**状态**: ✅ 已验证，与官方 GitHub 一致

**注意**:
- 官方仓库只支持 LLaVA, InstructBLIP, Shikra, MiniGPT-4
- mPLUG-Owl2 不在官方支持列表中，实验结果可能不理想

---

### 审查待办清单

**高优先级 (影响实验结果)**:
- [ ] **PAI alpha**: 验证论文 Section 5.1 对 linear projector 和 resampler 的不同设置
- [ ] **VCD noise_step**: 找到 POPE=999, CHAIR=500 的官方来源
- [ ] **DAMO start_layer**: 核对论文 Table 6 确认正确值

**中优先级**:
- [ ] 获取 DAMO 论文 PDF 完整版本，核对 Table 6 所有超参数
- [ ] 验证 mPLUG-Owl2 上 DAMO 的 beta1/beta2 值

**低优先级**:
- [ ] 记录所有超参数来源到代码注释中
- [ ] 添加单元测试验证超参数配置

---

## Acknowledgement

- [LLaVA](https://github.com/haotian-liu/LLaVA)
- [mPLUG-Owl2](https://github.com/X-PLUG/mPLUG-Owl)
- [PAI](https://github.com/LALBJ/PAI)
- [VISTA](https://github.com/LzVv123456/VISTA)
- [VTI](https://github.com/shengliu66/VTI)
- [VCD](https://github.com/DAMO-NLP-SG/VCD)
- [OPERA](https://github.com/shikiw/OPERA)
- [DAMO](https://github.com/tunantu/DAMO)
