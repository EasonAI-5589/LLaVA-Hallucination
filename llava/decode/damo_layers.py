"""
DAMO (Decoding by Accumulating Activations Momentum) Layer Implementation

Implements momentum accumulation across transformer layers with
cosine similarity-based adaptive weighting.

Reference: Decoding by Accumulating Activations Momentum for Mitigating
Hallucination in Large Vision-Language Models (EMNLP 2024)
"""

import torch
from torch import nn
from torch.nn import functional as F
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field


@dataclass
class DAMOState:
    """State for tracking momentum across layers."""
    momentum: Optional[torch.Tensor] = None
    momentum_weight: float = 0.3
    start_layer: int = 2
    num_layers: int = 32
    sla_logits: List[torch.Tensor] = field(default_factory=list)
    current_layer: int = 0


def cosine_similarity_per_token(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Compute cosine similarity between two tensors along the last dimension.

    Args:
        x: Tensor of shape (batch, seq_len, hidden_dim)
        y: Tensor of shape (batch, seq_len, hidden_dim)

    Returns:
        Tensor of shape (batch, seq_len) with cosine similarity per token
    """
    x_norm = F.normalize(x, p=2, dim=-1)
    y_norm = F.normalize(y, p=2, dim=-1)
    similarity = (x_norm * y_norm).sum(dim=-1)
    return similarity


def accumulate_momentum(
    hidden_states: torch.Tensor,
    momentum: Optional[torch.Tensor],
    layer_idx: int,
    momentum_weight: float = 0.3,
    start_layer: int = 2,
    num_layers: int = 32,
) -> torch.Tensor:
    """
    Accumulate momentum with cosine similarity-based adaptive weighting.

    The momentum accumulation formula:
        weight = 1 + similarity * momentum_weight * ((layer_idx - 1) / num_layers)
        new_momentum = momentum * weight + hidden_states * (1 - weight + 1)

    Args:
        hidden_states: Current layer hidden states (batch, seq_len, hidden_dim)
        momentum: Accumulated momentum from previous layers
        layer_idx: Current layer index
        momentum_weight: Base weight for similarity scaling
        start_layer: Layer to start momentum accumulation
        num_layers: Total number of layers (for weight scaling)

    Returns:
        Updated momentum tensor
    """
    if layer_idx < start_layer:
        # Before start_layer, just use hidden_states as initial momentum
        return hidden_states.clone()

    if momentum is None:
        return hidden_states.clone()

    # Compute cosine similarity between momentum and current hidden states
    similarity = cosine_similarity_per_token(momentum, hidden_states)
    similarity = similarity.unsqueeze(-1)  # (batch, seq_len, 1)

    # Compute adaptive weight
    layer_scale = (layer_idx - 1) / num_layers
    weight = 1 + similarity * momentum_weight * layer_scale

    # Update momentum
    # Original: momentum * weight + hidden_states * (1 - weight + 1)
    # = momentum * weight + hidden_states * (2 - weight)
    new_momentum = momentum * weight + hidden_states * (2 - weight)

    return new_momentum


class DAMOHook:
    """
    Forward hook for DAMO momentum accumulation.
    """
    def __init__(
        self,
        damo_state: DAMOState,
        layer_idx: int,
        sla_layers: Optional[List[int]] = None,
        sla_alpha: Optional[float] = None,
        lm_head: Optional[nn.Module] = None,
        norm: Optional[nn.Module] = None,
    ):
        self.damo_state = damo_state
        self.layer_idx = layer_idx
        self.sla_layers = sla_layers or []
        self.sla_alpha = sla_alpha
        self.lm_head = lm_head
        self.norm = norm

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
        else:
            hidden_states = output

        # Accumulate momentum
        new_momentum = accumulate_momentum(
            hidden_states,
            self.damo_state.momentum,
            self.layer_idx,
            self.damo_state.momentum_weight,
            self.damo_state.start_layer,
            self.damo_state.num_layers,
        )
        self.damo_state.momentum = new_momentum

        # Compute SLA logits if this is a target layer
        if self.layer_idx in self.sla_layers and self.lm_head is not None and self.norm is not None:
            # Apply norm and lm_head to get early logits
            with torch.no_grad():
                normalized = self.norm(hidden_states)
                early_logits = self.lm_head(normalized)
                # Only keep last token logits
                self.damo_state.sla_logits.append(early_logits[:, -1:, :])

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


def get_norm_and_lm_head(model):
    """
    Get the final norm layer and LM head from a model.
    """
    norm = None
    lm_head = None

    # Try Llama/LLaVA style
    if hasattr(model, 'model') and hasattr(model.model, 'norm'):
        norm = model.model.norm
    if hasattr(model, 'lm_head'):
        lm_head = model.lm_head

    # Try GPT style
    if norm is None and hasattr(model, 'transformer'):
        if hasattr(model.transformer, 'ln_f'):
            norm = model.transformer.ln_f

    return norm, lm_head


# Store hooks for cleanup
_damo_hooks: List = []


def add_damo_hooks(
    model,
    damo_state: DAMOState,
    sla_layers: Optional[List[int]] = None,
    sla_alpha: Optional[float] = None,
):
    """
    Add DAMO hooks to model's transformer layers.

    Args:
        model: The language model
        damo_state: DAMO state for tracking momentum
        sla_layers: Layers to compute SLA logits from
        sla_alpha: SLA mixing weight
    """
    global _damo_hooks
    _damo_hooks = []

    layers = get_transformer_layers(model)
    norm, lm_head = get_norm_and_lm_head(model)

    # Update state with actual number of layers
    damo_state.num_layers = len(layers)
    damo_state.momentum = None
    damo_state.sla_logits = []

    for layer_idx, layer in enumerate(layers):
        hook = DAMOHook(
            damo_state=damo_state,
            layer_idx=layer_idx,
            sla_layers=sla_layers,
            sla_alpha=sla_alpha,
            lm_head=lm_head,
            norm=norm,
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
