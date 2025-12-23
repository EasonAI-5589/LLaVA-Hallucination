# LLaVA-Hallucination Project Memory

## Project Overview
Hallucination mitigation methods benchmark for Vision-Language Models (LLaVA-1.5-7B, mPLUG-Owl2).

## Completed Experiments

### LLaVA-1.5-7B POPE
| Method | COCO | GQA | A-OKVQA | Status |
|--------|------|-----|---------|--------|
| Greedy | Done | Done | Done | Baseline |
| PAI (ECCV24) | Done | Done | Done | alpha=0.5, gamma=1.1, cfg |
| VISTA (ICML25) | Done | Done | Done | **COCO improved, others mixed** |
| VCD (CVPR24) | Pending | Pending | Pending | alpha=1.0, beta=0.1, noise_step=999 |
| DAMO (ICLR25) | Pending | Pending | Pending | beta1=0.20, beta2=0.40, tau=-0.30 |

### LLaVA-1.5-7B CHAIR
| Method | Status | Hyperparameters |
|--------|--------|-----------------|
| Greedy | Done | Baseline |
| PAI | Done | alpha=0.5, gamma=1.1, cfg |
| VISTA | Pending | vsv-lambda=0.17, sla-alpha=0.3 |
| VCD | Pending | alpha=1.0, beta=0.1, noise_step=500 |
| DAMO | Pending | beta1=0.05, beta2=0.20, tau=-0.30 |

### mPLUG-Owl2 POPE
| Method | COCO | GQA | A-OKVQA | Status |
|--------|------|-----|---------|--------|
| Greedy | Done | Done | Done | Baseline |
| PAI (ECCV24) | Done | Done | Done | alpha=0.5, gamma=1.1, cfg |
| VISTA (ICML25) | Done | Done | Done | **No improvement** (not officially supported) |
| DAMO (ICLR25) | Pending | Pending | Pending | beta1=0.40, beta2=0.60, tau=-0.30 |

### mPLUG-Owl2 CHAIR
| Method | Status | Hyperparameters |
|--------|--------|-----------------|
| Greedy | Done | Baseline |
| PAI | Pending | alpha=0.5, gamma=1.1, cfg |
| DAMO | Pending | beta1=0.60, beta2=0.80, tau=-0.30 (MME params) |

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

### Priority 1: LLaVA POPE (VCD, DAMO)
```bash
# VCD
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh --decode vcd --dataset coco
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh --decode vcd --dataset gqa
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh --decode vcd --dataset aokvqa

# DAMO
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh --decode damo --dataset coco
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh --decode damo --dataset gqa
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh --decode damo --dataset aokvqa
```

### Priority 2: mPLUG-Owl2 POPE DAMO
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh --decode damo --dataset coco
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh --decode damo --dataset gqa
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh --decode damo --dataset aokvqa
```

### Priority 3: CHAIR Experiments
```bash
# LLaVA CHAIR
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh --decode vista --vsv --vsv-lambda 0.17 --sla --sla-alpha 0.3
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh --decode vcd --vcd-noise-step 500
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh --decode damo

# mPLUG CHAIR
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh --decode pai
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh --decode damo
```

## Bug Fixes Made

1. **SLA not working**: Added SLA logic to forward() in `llava_llama.py` and `modeling_mplug_owl2.py`
2. **mPLUG VISTA obtain_vsv error**: Fixed hidden states format in `mplug_owl2/decode/vista.py`
3. **model_chair.py import**: Changed from `llava.decode` to `mplug_owl2.decode`
4. **VISTA config print**: Added SLA status to debug output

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
