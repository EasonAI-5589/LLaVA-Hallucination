"""
Decoding methods for InstructBLIP hallucination mitigation.

This module provides implementations of various decoding strategies:
- PAI (ECCV 2024): Penalize Attention Input
- VISTA (ICML 2025): Visual Self-verification Augmentation
- VCD (CVPR 2024): Visual Contrastive Decoding
- DAMO (ICLR 2025): Decoding by Accumulating Activations Momentum

Note: InstructBLIP architecture differs from LLaVA:
- Uses Q-Former instead of MLP projector
- 32 visual tokens vs 576 in LLaVA
- Different attention pattern between visual and text tokens
- Uses inputs_embeds for generation instead of input_ids + images
"""

# PAI
from .pai_attention import llama_modify_instructblip
from .pai_cfg import CFGLogitsInstructBLIP
from .decode_utils import PAIConfig, apply_pai_decode_instructblip, reset_pai_decode_instructblip

# VISTA (per-sample VSV, official approach)
from .vista_steering import obtain_vsv, add_logits_flag, remove_logits_flag
from .vista_layers import (
    VSVLayer, add_vsv_layers, remove_vsv_layers,
    SLALogitsProcessor, add_sla_hook, get_lm_pipeline
)
from .vista_utils import VISTAConfig, apply_vista_decode_instructblip

# VCD
from .vcd_noise import add_diffusion_noise, add_gaussian_noise
from .vcd_utils import VCDConfig, VCDLogitsProcessorInstructBLIP, create_distorted_image, apply_vcd_decode_instructblip

# DAMO
from .damo import DAMOConfig, DAMOState, apply_damo_decode_instructblip

# FFN Weaken
from .ffn_weaken import FFNWeakenConfig, apply_ffn_weaken, apply_ffn_weaken_instructblip

__all__ = [
    # PAI
    'llama_modify_instructblip', 'CFGLogitsInstructBLIP',
    'PAIConfig', 'apply_pai_decode_instructblip', 'reset_pai_decode_instructblip',
    # VISTA (per-sample VSV, official approach)
    'obtain_vsv', 'add_logits_flag', 'remove_logits_flag',
    'VSVLayer', 'add_vsv_layers', 'remove_vsv_layers',
    'SLALogitsProcessor', 'add_sla_hook', 'get_lm_pipeline',
    'VISTAConfig', 'apply_vista_decode_instructblip',
    # VCD
    'add_diffusion_noise', 'add_gaussian_noise',
    'VCDConfig', 'VCDLogitsProcessorInstructBLIP', 'create_distorted_image', 'apply_vcd_decode_instructblip',
    # DAMO
    'DAMOConfig', 'DAMOState', 'apply_damo_decode_instructblip',
    # FFN Weaken
    'FFNWeakenConfig', 'apply_ffn_weaken', 'apply_ffn_weaken_instructblip',
]
