"""
DAMO (Decoding by Accumulating Activations Momentum) Utilities

DAMO mitigates hallucination by enforcing decoding consistency across layers
using momentum-inspired aggregation. When the cosine similarity between
aggregated previous hidden states and current hidden states falls below
a threshold, it applies a correction.

Reference: DAMO: Decoding by Accumulating Activations Momentum for Mitigating
Hallucinations in Vision-Language Models (ICLR 2025)

Official hyperparameters (Table 6 - LLaVA POPE):
    - alpha: 0.7 (exponential decay for soft weight aggregation, fixed for all)
    - beta1: 0.20 (weight for current hidden states in correction)
    - beta2: 0.40 (weight for aggregated hidden states in correction)
    - tau: -0.30 (cosine similarity threshold, can be negative)
"""

from dataclasses import dataclass
from typing import Optional, Callable
import torch

from .damo_layers import add_damo_hooks, remove_damo_hooks, DAMOState
from .layer_aggregator import SoftWeightAggregator


@dataclass
class DAMOConfig:
    """Configuration for DAMO decoding.

    Official ICLR 2025 paper hyperparameters (Table 6):

    For LLaVA POPE:
        alpha = 0.7  (soft weight exponential decay)
        beta1 = 0.20 (current hidden weight)
        beta2 = 0.40 (aggregated hidden weight)
        tau = -0.30  (cosine similarity threshold)

    Correction formula:
        if cos_sim < tau:
            hidden = beta1 * current + beta2 * aggregated
    """

    # Alpha: Exponential decay factor for soft weight aggregation (fixed at 0.7)
    # weights[i] = alpha^(n-i-1), later layers get higher weights
    alpha: float = 0.7

    # Beta1: Weight for current hidden states when applying correction
    beta1: float = 0.20

    # Beta2: Weight for aggregated hidden states when applying correction
    beta2: float = 0.40

    # Tau: Cosine similarity threshold (can be negative!)
    # Apply correction when cos_sim < tau
    tau: float = -0.30

    # Layer to start applying DAMO correction (0-indexed)
    start_layer: int = 1


def apply_damo_decode(
    model,
    damo_config: DAMOConfig,
) -> Callable:
    """
    Apply DAMO decoding method.

    Args:
        model: The language model
        damo_config: DAMO configuration

    Returns:
        cleanup_fn: Function to call after generation to remove hooks
    """
    # Create DAMO state with official hyperparameters
    damo_state = DAMOState(
        previous_hidden=[],
        aggregator=SoftWeightAggregator(alpha=damo_config.alpha),
        tau=damo_config.tau,
        beta1=damo_config.beta1,
        beta2=damo_config.beta2,
        start_layer=damo_config.start_layer,
    )

    # Add hooks
    add_damo_hooks(model, damo_state)

    def cleanup():
        """Cleanup function to remove DAMO hooks."""
        remove_damo_hooks(model)
        damo_state.reset()

    return cleanup
