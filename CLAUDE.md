# LLaVA-Hallucination Project Memory

## Project Overview
Hallucination mitigation methods benchmark for Vision-Language Models (LLaVA-1.5-7B, mPLUG-Owl2).

## Completed Experiments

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

1. **VISTA on mPLUG-Owl2**: No improvement with LLaVA hyperparameters. Official VISTA only supports LLaVA, InstructBLIP, Shikra, MiniGPT-4. Skip for mPLUG-Owl2.

2. **PAI on mPLUG-Owl2**: Slight improvement on COCO, minimal on other datasets.

3. **DAMO on both models**: **No improvement at all** - results identical to Greedy baseline on both LLaVA and mPLUG-Owl2. Likely issue: cosine similarity threshold (tau=-0.30) never triggers correction. Needs further investigation - skip for now.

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

## Next Steps

1. Run mPLUG-Owl2 POPE DAMO (coco, gqa, aokvqa)
2. Run mPLUG-Owl2 CHAIR (PAI, DAMO)
3. Run LLaVA-1.5-7B experiments (PAI, VISTA, DAMO)

## Commands for Next Session

```bash
# mPLUG POPE DAMO
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh --decode damo --dataset coco
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh --decode damo --dataset gqa
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/pope_decode.sh --decode damo --dataset aokvqa

# mPLUG CHAIR
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh --decode pai
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/mplug_owl2/chair.sh --decode damo
```

## Bug Fixes Made This Session

1. **mPLUG VISTA obtain_vsv error**: Fixed hidden states format in `mplug_owl2/decode/vista.py`
2. **model_chair.py import**: Changed from `llava.decode` to `mplug_owl2.decode`
3. **VISTA config print**: Added SLA status to debug output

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
