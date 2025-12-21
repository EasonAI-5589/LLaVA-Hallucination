"""
DAMO (Decoding by Accumulating Activations Momentum) for mPLUG-Owl2

Adapted for mPLUG-Owl2 architecture.

Reference: DAMO: Decoding by Accumulating Activations Momentum for Mitigating
Hallucinations in Vision-Language Models (ICLR 2025)

Official hyperparameters (Table 6 - LLaVA POPE):
    - alpha: 0.7 (exponential decay for soft weight aggregation)
    - beta1: 0.20 (weight for current hidden states in correction)
    - beta2: 0.40 (weight for aggregated hidden states in correction)
    - tau: -0.30 (cosine similarity threshold, can be negative)
"""

import torch
from torch import nn
from torch.nn import functional as F
from dataclasses import dataclass, field
from typing import Optional, List, Callable


@dataclass
class DAMOConfig:
    """Configuration for DAMO decoding.

    Official ICLR 2025 paper hyperparameters (Table 6):
        alpha = 0.7  (soft weight exponential decay)
        beta1 = 0.20 (current hidden weight)
        beta2 = 0.40 (aggregated hidden weight)
        tau = -0.30  (cosine similarity threshold)

    Correction formula:
        if cos_sim < tau:
            hidden = beta1 * current + beta2 * aggregated
    """
    alpha: float = 0.7
    beta1: float = 0.20
    beta2: float = 0.40
    tau: float = -0.30
    start_layer: int = 1


class SoftWeightAggregator(nn.Module):
    """
    Aggregates hidden states from multiple layers using soft weighting.

    Official DAMO paper uses exponential decay with alpha=0.7:
        weights[i] = alpha^(n-i-1)
    """

    def __init__(self, alpha: float = 0.7):
        super().__init__()
        self.alpha = alpha

    def _compute_weights(self, n: int, device: torch.device) -> torch.Tensor:
        """Compute exponential decay weights for n layers."""
        if n == 0:
            return torch.tensor([], device=device)
        if n == 1:
            return torch.tensor([1.0], device=device)

        # Official DAMO: weights[i] = alpha^(n-i-1)
        exponents = torch.arange(n - 1, -1, -1, dtype=torch.float32, device=device)
        weights = torch.pow(self.alpha, exponents)
        weights = weights / weights.sum()
        return weights

    def forward(self, hidden_states_list: List[torch.Tensor]) -> torch.Tensor:
        """Aggregate hidden states from multiple layers."""
        if not hidden_states_list:
            raise ValueError("Cannot aggregate empty list of hidden states")
        if len(hidden_states_list) == 1:
            return hidden_states_list[0]

        stacked = torch.stack(hidden_states_list, dim=0)
        n = len(hidden_states_list)
        weights = self._compute_weights(n, stacked.device)
        weights = weights.to(dtype=stacked.dtype)

        # Weighted sum: (n,) @ (n, batch, seq, hidden) -> (batch, seq, hidden)
        weights = weights.view(-1, 1, 1, 1)
        aggregated = (stacked * weights).sum(dim=0)
        return aggregated


@dataclass
class DAMOState:
    """State for tracking hidden states across layers."""
    previous_hidden: List[torch.Tensor] = field(default_factory=list)
    aggregator: Optional[SoftWeightAggregator] = None
    tau: float = -0.30
    beta1: float = 0.20
    beta2: float = 0.40
    start_layer: int = 1

    def reset(self):
        """Reset state for new generation."""
        self.previous_hidden = []


def compute_batch_cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute mean cosine similarity between two tensors."""
    x_flat = x.reshape(x.size(0), -1)
    y_flat = y.reshape(y.size(0), -1)
    cos_sim = F.cosine_similarity(x_flat, y_flat, dim=-1)
    return cos_sim.mean().item()


class DAMOLayerHook:
    """
    Forward hook for DAMO layer-wise correction.

    Official correction formula:
        if cos_sim < tau:
            hidden = beta1 * current + beta2 * aggregated
    """

    def __init__(self, damo_state: DAMOState, layer_idx: int):
        self.damo_state = damo_state
        self.layer_idx = layer_idx

    def __call__(self, module, input, output):
        """Hook called after each transformer layer."""
        # Get hidden states from output
        if isinstance(output, tuple):
            hidden_states = output[0]
            rest = output[1:]
        else:
            hidden_states = output
            rest = ()

        # Reset previous_hidden at the start of each forward pass (Layer 0)
        # This is critical for autoregressive generation where:
        # - Prefill: hidden states have shape [batch, seq_len, hidden_dim]
        # - Decode: hidden states have shape [batch, 1, hidden_dim]
        # Without reset, torch.stack fails due to mismatched tensor sizes
        if self.layer_idx == 0:
            self.damo_state.previous_hidden = []

        # Skip if before start layer
        if self.layer_idx < self.damo_state.start_layer:
            self.damo_state.previous_hidden.append(hidden_states.detach())
            return output

        # Skip if no previous hidden states
        if not self.damo_state.previous_hidden:
            self.damo_state.previous_hidden.append(hidden_states.detach())
            return output

        # Compute aggregated hidden states from previous layers
        agg_hidden = self.damo_state.aggregator(self.damo_state.previous_hidden)

        # Compute cosine similarity
        cos_sim = compute_batch_cosine_similarity(agg_hidden, hidden_states)

        # Apply correction if similarity is below threshold
        if cos_sim < self.damo_state.tau:
            beta1 = self.damo_state.beta1
            beta2 = self.damo_state.beta2
            corrected_hidden = beta1 * hidden_states + beta2 * agg_hidden

            self.damo_state.previous_hidden.append(corrected_hidden.detach())

            if rest:
                return (corrected_hidden,) + rest
            else:
                return corrected_hidden
        else:
            self.damo_state.previous_hidden.append(hidden_states.detach())
            return output


# Store hooks for cleanup
_damo_hooks: List = []


def get_mplug_owl2_layers(model):
    """Get the transformer layers from mPLUG-Owl2 model."""
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    raise ValueError("Could not find transformer layers in mPLUG-Owl2 model")


def add_damo_hooks(model, damo_state: DAMOState):
    """Add DAMO hooks to model's transformer layers."""
    global _damo_hooks
    _damo_hooks = []

    layers = get_mplug_owl2_layers(model)

    if damo_state.aggregator is None:
        damo_state.aggregator = SoftWeightAggregator(alpha=0.7)

    damo_state.reset()

    for layer_idx, layer in enumerate(layers):
        hook = DAMOLayerHook(damo_state=damo_state, layer_idx=layer_idx)
        handle = layer.register_forward_hook(hook)
        _damo_hooks.append(handle)


def remove_damo_hooks(model):
    """Remove DAMO hooks from model."""
    global _damo_hooks
    for handle in _damo_hooks:
        handle.remove()
    _damo_hooks = []


def apply_damo_decode(model, damo_config: DAMOConfig) -> Callable:
    """
    Apply DAMO decoding to mPLUG-Owl2.

    Args:
        model: The mPLUG-Owl2 model
        damo_config: DAMO configuration

    Returns:
        cleanup_fn: Function to call after generation to remove hooks
    """
    damo_state = DAMOState(
        previous_hidden=[],
        aggregator=SoftWeightAggregator(alpha=damo_config.alpha),
        tau=damo_config.tau,
        beta1=damo_config.beta1,
        beta2=damo_config.beta2,
        start_layer=damo_config.start_layer,
    )

    add_damo_hooks(model, damo_state)

    def cleanup():
        """Cleanup function to remove DAMO hooks."""
        remove_damo_hooks(model)
        damo_state.reset()

    return cleanup
