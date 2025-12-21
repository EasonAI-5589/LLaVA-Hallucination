"""
DAMO (Decoding by Accumulating Activations Momentum) Utilities

DAMO mitigates hallucination by enforcing decoding consistency across layers
using momentum-inspired aggregation. When the cosine similarity between
aggregated previous hidden states and current hidden states falls below
a threshold, it applies a correction.

Reference: DAMO: Decoding by Accumulating Activations Momentum for Mitigating
Hallucinations in Vision-Language Models (ICLR 2025)

Official hyperparameters:
    - tau: 0.7 (cosine similarity threshold)
    - alpha: 0.89 (mixing weight for current hidden states)
    - aggregation strategy: exponential_increase
"""

from dataclasses import dataclass
from typing import Optional, Callable
import torch

from .damo_layers import add_damo_hooks, remove_damo_hooks, DAMOState
from .layer_aggregator import SoftWeightAggregator


@dataclass
class DAMOConfig:
    """Configuration for DAMO decoding.

    Official ICLR 2025 paper defaults:
        tau = 0.7
        alpha = 0.89
        aggregation_strategy = "exponential_increase"
    """

    # Cosine similarity threshold - apply correction when sim < tau
    tau: float = 0.7

    # Mixing weight: corrected = alpha * current + (1 - alpha) * aggregated
    alpha: float = 0.89

    # Layer to start applying DAMO correction (0-indexed)
    start_layer: int = 1

    # Aggregation strategy for combining previous hidden states
    # Options: "uniform", "linear_increase", "exponential_increase", "linear_decrease"
    aggregation_strategy: str = "exponential_increase"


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
    # Create DAMO state
    damo_state = DAMOState(
        previous_hidden=[],
        aggregator=SoftWeightAggregator(strategy=damo_config.aggregation_strategy),
        tau=damo_config.tau,
        alpha=damo_config.alpha,
        start_layer=damo_config.start_layer,
    )

    # Add hooks
    add_damo_hooks(model, damo_state)

    def cleanup():
        """Cleanup function to remove DAMO hooks."""
        remove_damo_hooks(model)
        damo_state.reset()

    return cleanup
