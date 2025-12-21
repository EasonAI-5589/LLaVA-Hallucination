"""
mPLUG-Owl2 Decoding Strategies

Provides hallucination mitigation methods adapted for mPLUG-Owl2 architecture.
"""

from .pai import PAIConfig, apply_pai_decode
from .damo import DAMOConfig, apply_damo_decode

__all__ = [
    'PAIConfig',
    'apply_pai_decode',
    'DAMOConfig',
    'apply_damo_decode',
]
