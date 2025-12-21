"""
mPLUG-Owl2 Decoding Strategies

Provides hallucination mitigation methods adapted for mPLUG-Owl2 architecture.
"""

from .pai import PAIConfig, apply_pai_decode

__all__ = [
    'PAIConfig',
    'apply_pai_decode',
]
