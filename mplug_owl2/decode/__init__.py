"""
mPLUG-Owl2 Decoding Strategies

Provides hallucination mitigation methods adapted for mPLUG-Owl2 architecture.
"""

from .pai import PAIConfig, apply_pai_decode
from .damo import DAMOConfig, apply_damo_decode
from .vista import (
    VISTAConfig,
    obtain_vsv,
    add_vsv_layers,
    remove_vsv_layers,
    add_logits_flag,
    remove_logits_flag,
    get_sla_logits,
)
from .vcd import VCDConfig, prepare_vcd_inputs, vcd_generate, apply_vcd_decode
from .ffn_weaken import FFNWeakenConfig, apply_ffn_weaken, remove_ffn_weaken

# VTI uses llava implementation
from llava.decode import VTIConfig, compute_vti_directions, apply_vti_decode

__all__ = [
    'PAIConfig',
    'apply_pai_decode',
    'DAMOConfig',
    'apply_damo_decode',
    'VISTAConfig',
    'obtain_vsv',
    'add_vsv_layers',
    'remove_vsv_layers',
    'add_logits_flag',
    'remove_logits_flag',
    'get_sla_logits',
    # VCD
    'VCDConfig',
    'prepare_vcd_inputs',
    'vcd_generate',
    'apply_vcd_decode',
    # VTI (from llava)
    'VTIConfig',
    'compute_vti_directions',
    'apply_vti_decode',
    # FFN Weaken
    'FFNWeakenConfig',
    'apply_ffn_weaken',
    'remove_ffn_weaken',
]
