"""
DAMO (Decoding by Accumulating Activations Momentum) Layer Implementation

Implements layer-wise hidden state aggregation with cosine similarity-based
adaptive correction to mitigate hallucinations.

Reference: DAMO: Decoding by Accumulating Activations Momentum for Mitigating
Hallucinations in Vision-Language Models (ICLR 2025)

Key insight: VLMs tend to "overthink" during final decoding stages, making
significant prediction shifts in the last few layers. DAMO enforces decoding
consistency across layers using momentum-inspired aggregation.

Official hyperparameters (Table 6 - LLaVA POPE):
    alpha = 0.7   (soft weight exponential decay)
    beta1 = 0.20  (current hidden weight in correction)
    beta2 = 0.40  (aggregated hidden weight in correction)
    tau = -0.30   (cosine similarity threshold)

Correction formula:
    if cos_sim < tau:
        hidden = beta1 * current + beta2 * aggregated
"""

import torch
from torch import nn
from torch.nn import functional as F
from typing import Optional, List
from dataclasses import dataclass, field

from .layer_aggregator import SoftWeightAggregator


@dataclass
class DAMOState:
    """State for tracking hidden states across layers.

    Official hyperparameters from Table 6 (LLaVA POPE):
        alpha = 0.7   (for soft weight aggregation)
        beta1 = 0.20  (current hidden weight)
        beta2 = 0.40  (aggregated hidden weight)
        tau = -0.30   (cosine similarity threshold)
    """
    previous_hidden: List[torch.Tensor] = field(default_factory=list)
    aggregator: Optional[SoftWeightAggregator] = None

    # Cosine similarity threshold (can be negative!)
    tau: float = -0.30

    # Correction weights: hidden = beta1 * current + beta2 * aggregated
    beta1: float = 0.20  # Weight for current hidden states
    beta2: float = 0.40  # Weight for aggregated hidden states

    # Start applying DAMO from this layer
    start_layer: int = 1

    def reset(self):
        """Reset state for new generation."""
        self.previous_hidden = []


def compute_batch_cosine_similarity(
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    """
    Compute mean cosine similarity between two tensors.

    Args:
        x: Tensor of shape (batch, seq_len, hidden_dim)
        y: Tensor of shape (batch, seq_len, hidden_dim)

    Returns:
        Mean cosine similarity as a float
    """
    # Flatten to (batch, -1)
    x_flat = x.reshape(x.size(0), -1)
    y_flat = y.reshape(y.size(0), -1)

    # Compute cosine similarity per batch
    cos_sim = F.cosine_similarity(x_flat, y_flat, dim=-1)

    # Return mean similarity
    return cos_sim.mean().item()


class DAMOLayerHook:
    """
    Forward hook for DAMO layer-wise correction.

    This hook:
    1. Stores hidden states from each layer
    2. Computes aggregated hidden states from previous layers
    3. Applies correction when cosine similarity is below threshold

    Official correction formula:
        if cos_sim < tau:
            hidden = beta1 * current + beta2 * aggregated
    """

    def __init__(
        self,
        damo_state: DAMOState,
        layer_idx: int,
    ):
        self.damo_state = damo_state
        self.layer_idx = layer_idx

    def __call__(self, module, input, output):
        """
        Hook called after each transformer layer.

        Args:
            module: The transformer layer
            input: Input to the layer
            output: Output from the layer (hidden_states, ...)
        """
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
        # Official formula: hidden = beta1 * current + beta2 * aggregated
        if cos_sim < self.damo_state.tau:
            beta1 = self.damo_state.beta1
            beta2 = self.damo_state.beta2
            corrected_hidden = beta1 * hidden_states + beta2 * agg_hidden

            # Store corrected hidden states
            self.damo_state.previous_hidden.append(corrected_hidden.detach())

            # Return corrected output
            if rest:
                return (corrected_hidden,) + rest
            else:
                return corrected_hidden
        else:
            # No correction needed
            self.damo_state.previous_hidden.append(hidden_states.detach())
            return output


def get_transformer_layers(model):
    """
    Get the transformer layers from a model.
    Handles different model architectures.
    """
    # Try common layer paths
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        return model.transformer.h
    if hasattr(model, 'gpt_neox') and hasattr(model.gpt_neox, 'layers'):
        return model.gpt_neox.layers

    # Fallback: search for ModuleList
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 10:
            return module

    raise ValueError("Could not find transformer layers in model")


# Store hooks for cleanup
_damo_hooks: List = []


def add_damo_hooks(
    model,
    damo_state: DAMOState,
):
    """
    Add DAMO hooks to model's transformer layers.

    Args:
        model: The language model
        damo_state: DAMO state for tracking hidden states
    """
    global _damo_hooks
    _damo_hooks = []

    layers = get_transformer_layers(model)

    # Initialize aggregator if not set (default alpha=0.7)
    if damo_state.aggregator is None:
        damo_state.aggregator = SoftWeightAggregator(alpha=0.7)

    # Reset state
    damo_state.reset()

    for layer_idx, layer in enumerate(layers):
        hook = DAMOLayerHook(
            damo_state=damo_state,
            layer_idx=layer_idx,
        )
        handle = layer.register_forward_hook(hook)
        _damo_hooks.append(handle)


def remove_damo_hooks(model):
    """
    Remove DAMO hooks from model.
    """
    global _damo_hooks
    for handle in _damo_hooks:
        handle.remove()
    _damo_hooks = []
