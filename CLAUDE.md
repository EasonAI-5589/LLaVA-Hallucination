# LLaVA-Hallucination Project Memory

## Project Overview
Hallucination mitigation methods benchmark for Vision-Language Models (LLaVA-1.5-7B, mPLUG-Owl2, InstructBLIP).

## Completed Experiments

### LLaVA-1.5-7B POPE ✅ 全部完成
| Method | COCO | GQA | A-OKVQA | Status |
|--------|------|-----|---------|--------|
| Greedy | Done | Done | Done | Baseline |
| PAI (ECCV24) | Done | Done | Done | alpha=0.5, gamma=1.1, cfg |
| VISTA (ICML25) | Done | Done | Done | **COCO improved, others mixed** |
| VCD (CVPR24) | Done | Done | Done | alpha=1.0, beta=0.1, noise_step=999 |
| DAMO (ICLR25) | Done | Done | Done | beta1=0.20, beta2=0.40, tau=-0.30 |

### LLaVA-1.5-7B CHAIR ✅ 全部完成
| Method | Status | Hyperparameters |
|--------|--------|-----------------|
| Greedy | Done | Baseline |
| PAI | Done | alpha=0.5, gamma=1.1, cfg |
| VISTA | Done | vsv-lambda=0.17, sla-alpha=0.3, **CHAIR_s=19.2 best** |
| VCD | Done | alpha=1.0, beta=0.1, noise_step=500 |
| DAMO | Done | beta1=0.05, beta2=0.20, tau=-0.30 |

### LLaVA-1.5-7B MME ✅ 全部完成
| Method | Status | Hyperparameters | Perception | Cognition |
|--------|--------|-----------------|------------|-----------|
| Greedy | Done | Baseline | 1505.72 | - |
| PAI | Done | alpha=0.5, gamma=1.1, cfg | 1508.88 | - |
| VISTA | Done | vsv-lambda=0.01, sla-alpha=0.3 | 1476.55 | 330.71 |
| DAMO | Done | beta1=0.05, beta2=0.20, tau=-0.30 | 1474.33 | - |
| **ILD** | Done | **str=0.02, L18, steps=1** | **1512.33** | 357.86 |

#### ILD MME 消融实验结果
- **最佳配置**: str=0.02, layer=18, steps=1, threshold=0.5, momentum=0.9
- **Perception**: 1512.33 (baseline=1505.72, **+6.6 improvement**)
- **关键发现**:
  - Layer 18 是唯一起作用的关键层
  - 极低 strength (0.02) 是最优的，比 POPE 设置 (0.7) 低 35 倍
  - denoise_steps=1 最优，增加步数反而降低性能
  - noise_threshold 和 momentum 对结果无影响

### VCLS (Visual-Contrastive Latent Steering) 实验结果

#### 方法概述
VCLS 使用视觉对比方向 `direction = normalize(h_visual - h_null)` 来引导 hidden states。

#### CHAIR 结果 (500 samples)
| Configuration | CHAIRs ↓ | CHAIRi ↓ | F1 | Δ CHAIRs |
|--------------|----------|----------|-----|----------|
| Greedy baseline | 67.0 | 39.6 | - | - |
| **VISTA** (vsv=0.17, sla=0.3) | **35.8** | **30.6** | 61.5 | **-31.2** |
| VCLS (mean + reverse + str=0.1) | 61.2 | 38.1 | 64.5 | -5.8 |

#### 关键发现
1. **VCLS 有效但效果有限**：减少 8.7% 的 CHAIRs（67.0→61.2）
2. **VISTA 大幅领先**：减少 46.6% 的 CHAIRs（67.0→35.8）
3. **Reverse direction 是关键**：正向 (h_visual - h_null) 会增加幻觉，反向才能减少
4. **Strength 饱和**：0.05-0.2 范围内效果一致，无法进一步优化
5. **Mean null image 最优**：优于 zero/gaussian null images

#### 技术细节
- **Null image types**: zero (all zeros), gaussian (noise), mean (gray 128)
- **Critical layer**: Layer 18
- **Steering 方式**: VISTA-style direction-space steering (保持 norm 不变)

#### 结论
VCLS 作为轻量级方法有一定效果，但 VISTA 的 SLA (Sensitive Layer Adaptation) 机制在开放生成任务上更为有效。ILD/VCLS 更适合二分类任务 (POPE) 和短答案任务 (MME)，不适合开放生成 (CHAIR)。

### mPLUG-Owl2 POPE ✅ 全部完成
| Method | COCO | GQA | A-OKVQA | Status |
|--------|------|-----|---------|--------|
| Greedy | Done | Done | Done | Baseline |
| PAI (ECCV24) | Done | Done | Done | alpha=0.5, gamma=1.1, cfg |
| VCD (CVPR24) | Done | Done | Done | alpha=1.0, beta=0.1, noise_step=999 |
| DAMO (ICLR25) | Done | Done | Done | beta1=0.40, beta2=0.60, tau=-0.30 |
| VISTA (ICML25) | Done | Done | Done | **No improvement** (not officially supported) |

### mPLUG-Owl2 CHAIR ✅ 全部完成
| Method | Status | Hyperparameters | Results |
|--------|--------|-----------------|---------|
| Greedy | Done | Baseline | - |
| PAI | Done | alpha=0.5, gamma=1.1, cfg | - |
| VCD | Done | alpha=1.0, beta=0.1, noise_step=500 | - |
| DAMO | Done | beta1=0.60, beta2=0.80, tau=-0.30 | - |
| VISTA | Done | vsv-lambda=0.17, sla-alpha=0.3 | CHAIRs=69.8, CHAIRi=42.1, F1=59.7 |

### mPLUG-Owl2 MME ✅ 全部完成
| Method | Status | Hyperparameters | Perception | Cognition |
|--------|--------|-----------------|------------|-----------|
| Greedy | Done | Baseline | 1459.48 | - |
| PAI | Done | alpha=0.2 (resampler), gamma=1.1, cfg | 1443.90 | - |
| VISTA | Done | vsv-lambda=0.01, sla-alpha=0.3 | 1445.93 | 318.21 |
| DAMO | Done | beta1=0.60, beta2=0.80, tau=-0.30 | 1460.84 | - |

### InstructBLIP POPE ✅ 大部分完成
| Method | COCO | GQA | A-OKVQA | Status |
|--------|------|-----|---------|--------|
| Greedy | Done | Done | Done | Baseline |
| PAI (ECCV24) | Done | Done | Done | alpha=0.2, gamma=1.1, cfg |
| VISTA (ICML25) | ⚠️ Missing adversarial | Done | Done | vsv-lambda=0.01, sla-alpha=0.3 |
| VCD (CVPR24) | Done | Done | Done | alpha=1.0, beta=0.1, noise_step=999 |
| DAMO (ICLR25) | Done | Done | Done | beta1=0.20, beta2=0.40, tau=-0.30 |

### InstructBLIP CHAIR ✅ 全部完成
| Method | Status | Hyperparameters |
|--------|--------|-----------------|
| Greedy | Done | Baseline |
| PAI | Done | alpha=0.2, gamma=1.1, cfg |
| VISTA | Done | vsv-lambda=0.17, sla-alpha=0.3 |
| VCD | Done | alpha=1.0, beta=0.1, noise_step=500 |
| DAMO | Done | beta1=0.05, beta2=0.20, tau=-0.30 |

## Key Findings

### LLaVA VISTA Results (ICML 2025)
| Dataset | Split | Greedy F1 | VISTA F1 | Delta |
|---------|-------|-----------|----------|-------|
| **COCO** | Random | 87.3 | 87.8 | **+0.5** |
| | Popular | 86.1 | 86.5 | **+0.4** |
| | Adversarial | 84.2 | 84.5 | **+0.3** |
| **A-OKVQA** | Random | 90.7 | 91.3 | **+0.6** |
| | Popular | 87.6 | 87.1 | -0.5 |
| | Adversarial | 81.8 | 81.2 | -0.6 |
| **GQA** | Random | 89.0 | 89.8 | **+0.8** |
| | Popular | 84.7 | 84.1 | -0.6 |
| | Adversarial | 82.3 | 81.9 | -0.4 |

**Conclusion**: VISTA improves on COCO (official tuned dataset), but shows mixed results on A-OKVQA/GQA. Random split improves but Popular/Adversarial decrease slightly.

### Other Findings
1. **VISTA on mPLUG-Owl2**: No improvement. Official VISTA only supports LLaVA, InstructBLIP, Shikra, MiniGPT-4.

2. **PAI on mPLUG-Owl2**: Slight improvement on COCO, minimal on other datasets.

3. **SLA Bug Fix**: Original implementation set flags but forward() never used them. Fixed by adding SLA logic to forward function in both `llava_llama.py` and `modeling_mplug_owl2.py`.

## Official Hyperparameters Reference

### DAMO (ICLR 2025 Table 6)
| Model | Task | alpha | beta1 | beta2 | tau |
|-------|------|-------|-------|-------|-----|
| LLaVA | POPE | 0.7 | 0.20 | 0.40 | -0.30 |
| LLaVA | CHAIR/MME | 0.7 | 0.05 | 0.20 | -0.30 |
| mPLUG-Owl2 | POPE | 0.7 | 0.40 | 0.60 | -0.30 |
| mPLUG-Owl2 | CHAIR/MME | 0.7 | 0.60 | 0.80 | -0.30 |

### PAI (ECCV 2024 Section 5.1)
- Linear projector models (LLaVA): alpha=0.5, gamma=1.1, CFG enabled
- Resampler models (MiniGPT-4): alpha=0.2, gamma=1.1, CFG enabled

### VISTA (ICML 2025)
- POPE: vsv-lambda=0.01, sla-alpha=0.3, sla-layers=25,30
- CHAIR: vsv-lambda=0.17, sla-alpha=0.3, sla-layers=25,30
- **Official only tested on COCO POPE**

### VCD (CVPR 2024 Section 4.1)
- POPE: alpha=1.0, beta=0.1, noise_step=999
- CHAIR: alpha=1.0, beta=0.1, noise_step=500

## Next Steps

### Priority 1: InstructBLIP COCO VISTA adversarial (缺失)
```bash
# 只需要跑 adversarial split
bash scripts/instructblip/pope.sh --dataset coco --decode vista --vsv --vsv-lambda 0.01 --sla --sla-alpha 0.3
```

### ~~Priority 2: mPLUG-Owl2 CHAIR VISTA~~ ✅ 已完成
```bash
# 已完成 - CHAIRs=69.8, CHAIRi=42.1, F1=59.7
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh --decode vista --vsv --vsv-lambda 0.17 --sla --sla-alpha 0.3
```

### ~~Priority 3: InstructBLIP POPE (All Methods)~~ ✅ 大部分完成
```bash
# Greedy baseline
bash scripts/instructblip/pope.sh --dataset coco --decode greedy
bash scripts/instructblip/pope.sh --dataset gqa --decode greedy
bash scripts/instructblip/pope.sh --dataset aokvqa --decode greedy

# PAI (alpha=0.2 for resampler/Q-Former models)
bash scripts/instructblip/pope.sh --dataset coco --decode pai --pai-alpha 0.2 --pai-gamma 1.1
bash scripts/instructblip/pope.sh --dataset gqa --decode pai --pai-alpha 0.2 --pai-gamma 1.1
bash scripts/instructblip/pope.sh --dataset aokvqa --decode pai --pai-alpha 0.2 --pai-gamma 1.1

# VISTA (officially supported for InstructBLIP)
bash scripts/instructblip/pope.sh --dataset coco --decode vista --vsv --vsv-lambda 0.01 --sla --sla-alpha 0.3
bash scripts/instructblip/pope.sh --dataset gqa --decode vista --vsv --vsv-lambda 0.01 --sla --sla-alpha 0.3
bash scripts/instructblip/pope.sh --dataset aokvqa --decode vista --vsv --vsv-lambda 0.01 --sla --sla-alpha 0.3

# VCD (noise_step=999 for POPE)
bash scripts/instructblip/pope.sh --dataset coco --decode vcd --vcd-noise-step 999
bash scripts/instructblip/pope.sh --dataset gqa --decode vcd --vcd-noise-step 999
bash scripts/instructblip/pope.sh --dataset aokvqa --decode vcd --vcd-noise-step 999

# DAMO
bash scripts/instructblip/pope.sh --dataset coco --decode damo --damo-alpha 0.7 --damo-beta1 0.20 --damo-beta2 0.40 --damo-tau -0.30
bash scripts/instructblip/pope.sh --dataset gqa --decode damo --damo-alpha 0.7 --damo-beta1 0.20 --damo-beta2 0.40 --damo-tau -0.30
bash scripts/instructblip/pope.sh --dataset aokvqa --decode damo --damo-alpha 0.7 --damo-beta1 0.20 --damo-beta2 0.40 --damo-tau -0.30
```

### Priority 3: InstructBLIP CHAIR (All Methods)
```bash
bash scripts/instructblip/chair.sh --decode greedy
bash scripts/instructblip/chair.sh --decode pai --pai-alpha 0.2 --pai-gamma 1.1
bash scripts/instructblip/chair.sh --decode vista --vsv --vsv-lambda 0.17 --sla --sla-alpha 0.3
bash scripts/instructblip/chair.sh --decode vcd --vcd-noise-step 500
bash scripts/instructblip/chair.sh --decode damo --damo-alpha 0.7 --damo-beta1 0.05 --damo-beta2 0.20 --damo-tau -0.30
```

## Bug Fixes Made

1. **SLA not working**: Added SLA logic to forward() in `llava_llama.py` and `modeling_mplug_owl2.py`
2. **mPLUG VISTA obtain_vsv error**: Fixed hidden states format in `mplug_owl2/decode/vista.py`
3. **model_chair.py import**: Changed from `llava.decode` to `mplug_owl2.decode`
4. **VISTA config print**: Added SLA status to debug output
5. **mPLUG-Owl2 scripts path fix**: Updated MODEL and DATA_DIR paths in `scripts/mplug_owl2/*.sh`
   - MODEL: `/share/project/guoyichen/models/mplug-owl2-llama2-7b`
   - DATA_DIR: `/share/project/guoyichen/eval`
6. **Conda environment activation**: Added `source conda.sh && conda activate llava` to mPLUG-Owl2 scripts
7. **COCO annotation path**: CHAIR evaluation needs `--coco_path /share/project/guoyichen/eval/coco/annotations`
8. **NLTK data**: Required `punkt_tab` and `averaged_perceptron_tagger_eng` packages

## DAMO Integration (Latest)

DAMO is now fully integrated into the LLaVA model. No separate apply/cleanup needed.

### Usage
```bash
# LLaVA POPE with DAMO
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
    --decode damo \
    --dataset coco \
    --damo-alpha 0.7 \
    --damo-beta1 0.20 \
    --damo-beta2 0.40 \
    --damo-tau -0.30 \
    --damo-start-layer 16
```

### Implementation Details
- `modeling_llama_damo.py`: Modified LlamaModel with probability-space momentum decoding
- Model loaded with `pruning_method="damo"` to use DAMOLlavaLlamaModel
- Hyperparameters set via `model.damo_params` dict
- No cleanup needed - decoding is built into the model forward pass

## InstructBLIP Integration (NEW)

### Architecture Overview
InstructBLIP uses a different architecture from LLaVA:
- **Vision Encoder**: EVA-CLIP ViT-g (same as BLIP-2)
- **Visual Token Processor**: Q-Former with 32 query tokens (vs LLaVA's 576)
- **LLM**: Vicuna-7B/13B
- **Key Difference**: Uses samples dict input format instead of input_ids + images

### Directory Structure
```
instructblip/
├── __init__.py
├── constants.py          # VISUAL_TOKEN_NUM=32, MODEL_CONFIGS
├── common/               # Utilities ported from LAVIS
│   ├── dist_utils.py
│   ├── registry.py
│   └── utils.py
├── model/
│   ├── builder.py        # load_instructblip_model()
│   ├── blip2.py          # Blip2Base class
│   ├── blip2_vicuna_instruct.py  # Main model
│   ├── Qformer.py        # Q-Former implementation
│   └── eva_vit.py        # EVA-ViT vision encoder
├── evaluate/
│   ├── model_vqa_pope.py # POPE evaluation with PAI/VISTA/VCD support
│   └── model_chair.py    # CHAIR evaluation
├── decode/               # Decoding methods for hallucination mitigation
│   ├── __init__.py
│   ├── pai_attention.py  # PAI attention modification
│   ├── pai_cfg.py        # PAI CFG logits processor
│   ├── decode_utils.py   # PAI config and utilities
│   ├── vista_layers.py   # VISTA VSV layers
│   ├── vista_steering.py # VISTA steering vector computation
│   ├── vista_utils.py    # VISTA config and utilities
│   ├── vcd_noise.py      # VCD diffusion noise
│   └── vcd_utils.py      # VCD config and utilities
```

### Usage
```python
from instructblip import load_instructblip_model

# Load model
model, vis_processor = load_instructblip_model(
    model_type="vicuna7b",  # or "vicuna13b"
    device="cuda",
)

# Prepare input
image_tensor = vis_processor(image).unsqueeze(0).to(model.device)
samples = {
    "image": image_tensor,
    "prompt": ["Describe this image."],
}

# Generate
outputs = model.generate(samples)
```

### Running Evaluations
```bash
# POPE Greedy baseline
bash scripts/instructblip/pope.sh --model-type vicuna7b --dataset coco

# POPE with PAI (alpha=0.2 for resampler models like InstructBLIP)
bash scripts/instructblip/pope.sh --dataset coco --decode pai --pai-alpha 0.2 --pai-gamma 1.1

# POPE with VISTA (officially supported)
bash scripts/instructblip/pope.sh --dataset coco --decode vista --vsv --vsv-lambda 0.01 --sla --sla-alpha 0.3

# POPE with VCD
bash scripts/instructblip/pope.sh --dataset coco --decode vcd --vcd-noise-step 999

# CHAIR evaluation
bash scripts/instructblip/chair.sh --model-type vicuna7b
```

### InstructBLIP Hyperparameters
Note: InstructBLIP uses Q-Former (resampler) with 32 visual tokens, similar to MiniGPT-4.

| Method | Parameter | Value | Notes |
|--------|-----------|-------|-------|
| PAI | alpha | 0.2 | (vs 0.5 for LLaVA linear projector) |
| PAI | gamma | 1.1 | CFG guidance scale |
| VISTA | vsv_lambda | 0.01 | (POPE), 0.17 (CHAIR) |
| VISTA | sla_alpha | 0.3 | SLA mixing weight |
| VCD | cd_alpha | 1.0 | Contrastive weight |
| VCD | cd_beta | 0.1 | Plausibility threshold |
| VCD | noise_step | 999 | (POPE), 500 (CHAIR) |

### TODO for InstructBLIP
**代码实现** (✅ 已完成，通过验证测试)
- [x] Port PAI decoding method (`test_pai.py` 6/6 通过)
- [x] Port VISTA decoding method (`test_vista.py` 通过)
- [x] Port VCD decoding method (`test_vcd.py` 6/6 通过)
- [x] Port DAMO decoding method (`test_damo.py` 通过)

**实验运行** (⏳ 待运行)
- [ ] Run POPE Greedy baseline (COCO, GQA, A-OKVQA)
- [ ] Run POPE + PAI (alpha=0.2, gamma=1.1)
- [ ] Run POPE + VISTA (vsv-lambda=0.01, sla-alpha=0.3)
- [ ] Run POPE + VCD (noise_step=999)
- [ ] Run POPE + DAMO (beta1=0.20, beta2=0.40, tau=-0.30)
- [ ] Run CHAIR baseline
- [ ] Run CHAIR + all methods
