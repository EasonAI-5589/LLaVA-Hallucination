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
]
