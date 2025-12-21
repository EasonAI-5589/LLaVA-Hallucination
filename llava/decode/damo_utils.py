"""
DAMO (Decoding by Accumulating Activations Momentum) Utilities

DAMO mitigates hallucination by:
1. Momentum accumulation: Accumulates hidden states across layers with
   cosine similarity-based adaptive weighting
2. SLA (Self-Logits Augmentation): Uses early layer logits to mix with
   final layer logits

Reference: Decoding by Accumulating Activations Momentum for Mitigating
Hallucination in Large Vision-Language Models (EMNLP 2024)
"""

from dataclasses import dataclass
from typing import Optional, Callable, List
import torch
from torch import nn

from .damo_layers import add_damo_hooks, remove_damo_hooks, DAMOState


@dataclass
class DAMOConfig:
    """Configuration for DAMO decoding."""

    # Momentum parameters
    use_momentum: bool = True
    momentum_weight: float = 0.3  # Base weight for similarity scaling
    start_layer: int = 2  # Layer to start momentum accumulation
    num_layers: int = 32  # Total number of layers (for weight scaling)

    # SLA (Self-Logits Augmentation) parameters
    use_sla: bool = True
    sla_layers: List[int] = None  # Early layers for logits computation, default [25, 30]
    sla_alpha: float = 0.3  # Mix weight for early layer logits

    def __post_init__(self):
        if self.sla_layers is None:
            self.sla_layers = [25, 30]


def parse_sla_layers(sla_layers_str: str) -> List[int]:
    """Parse SLA layers from comma-separated string."""
    if isinstance(sla_layers_str, list):
        return sla_layers_str
    return [int(x.strip()) for x in sla_layers_str.split(",")]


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
    # Create DAMO state to track momentum across layers
    damo_state = DAMOState(
        momentum=None,
        momentum_weight=damo_config.momentum_weight,
        start_layer=damo_config.start_layer,
        num_layers=damo_config.num_layers,
    )

    # Add hooks for momentum accumulation
    if damo_config.use_momentum:
        add_damo_hooks(
            model,
            damo_state,
            sla_layers=damo_config.sla_layers if damo_config.use_sla else None,
            sla_alpha=damo_config.sla_alpha if damo_config.use_sla else None,
        )

    def cleanup():
        """Cleanup function to remove DAMO hooks."""
        if damo_config.use_momentum:
            remove_damo_hooks(model)
        # Reset state
        damo_state.momentum = None
        damo_state.sla_logits = []

    return cleanup


def compute_sla_mixed_logits(
    final_logits: torch.Tensor,
    sla_logits: List[torch.Tensor],
    sla_alpha: float,
) -> torch.Tensor:
    """
    Compute Self-Logits Augmentation mixed logits.

    Args:
        final_logits: Final layer logits
        sla_logits: List of logits from early layers
        sla_alpha: Mix weight for early layer logits

    Returns:
        Mixed logits
    """
    if not sla_logits:
        return final_logits

    # Average early layer logits
    early_logits = torch.stack(sla_logits).mean(dim=0)

    # Mix with final logits
    mixed_logits = (1 - sla_alpha) * final_logits + sla_alpha * early_logits

    return mixed_logits


class DAMOLogitsProcessor:
    """
    LogitsProcessor that applies SLA (Self-Logits Augmentation).
    """
    def __init__(self, damo_state: 'DAMOState', sla_alpha: float = 0.3):
        self.damo_state = damo_state
        self.sla_alpha = sla_alpha

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Apply SLA to the logits."""
        if self.damo_state.sla_logits:
            # Average early layer logits (only take last token)
            early_logits = torch.stack(self.damo_state.sla_logits).mean(dim=0)
            if early_logits.shape[1] > 1:
                early_logits = early_logits[:, -1:, :]
            early_logits = early_logits.squeeze(1)

            # Mix with final logits
            scores = (1 - self.sla_alpha) * scores + self.sla_alpha * early_logits

            # Clear SLA logits for next step
            self.damo_state.sla_logits = []

        return scores
