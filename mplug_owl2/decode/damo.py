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
    """State for tracking hidden states across layers.

    Official DAMO (ICLR 2025) uses probability-space momentum decoding:
    - Computes probability deltas between consecutive layers
    - Tracks momentum of probability deltas
    - Applies correction when cosine similarity of deltas < tau
    """
    # Layer-wise state
    previous_hidden: List[torch.Tensor] = field(default_factory=list)
    aggregator: Optional[SoftWeightAggregator] = None

    # DAMO hyperparameters
    alpha: float = 0.7      # momentum decay for delta_p
    tau: float = -0.30
    beta1: float = 0.20     # weight for current increasement
    beta2: float = 0.40     # weight when correction triggered
    start_layer: int = 1

    # Probability-space momentum state (official DAMO)
    lm_head: Optional[nn.Module] = None
    prev_hidden_states: Optional[torch.Tensor] = None      # momentum of hidden increasement
    delta_hidden_states: Optional[torch.Tensor] = None     # momentum of probability delta

    def reset(self):
        """Reset state for new generation."""
        self.previous_hidden = []
        self.prev_hidden_states = None
        self.delta_hidden_states = None


def compute_batch_cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute mean cosine similarity between two tensors."""
    x_flat = x.reshape(x.size(0), -1)
    y_flat = y.reshape(y.size(0), -1)
    cos_sim = F.cosine_similarity(x_flat, y_flat, dim=-1)
    return cos_sim.mean().item()


class DAMOLayerHook:
    """
    Forward hook for DAMO layer-wise correction.

    Official DAMO (ICLR 2025) probability-space momentum decoding:
    1. Compute probability deltas: delta_p = P(layer_i) - P(layer_{i-1})
    2. Track momentum of delta_p with exponential decay (alpha)
    3. If cosine_similarity(current_delta_p, momentum_delta_p) < tau:
       - Apply hidden states correction using momentum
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

        # Reset state at the start of each forward pass (Layer 0)
        if self.layer_idx == 0:
            # Check if we're transitioning from prefill to decode (seq_len changes)
            if (self.damo_state.previous_hidden and
                len(self.damo_state.previous_hidden) > 0 and
                self.damo_state.previous_hidden[0].shape[1] != hidden_states.shape[1]):
                # Reset momentum states when transitioning
                self.damo_state.prev_hidden_states = None
                self.damo_state.delta_hidden_states = None

            self.damo_state.previous_hidden = []

        # Store hidden states for all layers
        self.damo_state.previous_hidden.append(hidden_states.detach())

        # Skip if before start layer or not enough previous layers
        if self.layer_idx < self.damo_state.start_layer:
            return output

        # Need at least 3 layers of hidden states for probability delta comparison
        if len(self.damo_state.previous_hidden) < 3:
            return output

        # Check if lm_head is available
        if self.damo_state.lm_head is None:
            return output

        # Get last 3 hidden states (current and 2 previous layers)
        h_current = hidden_states[:, -1:, :]  # [batch, 1, hidden]
        h_prev1 = self.damo_state.previous_hidden[-2][:, -1:, :]
        h_prev2 = self.damo_state.previous_hidden[-3][:, -1:, :]

        # Compute current increasement (for hidden states momentum)
        current_increasement = h_current - h_prev1

        # Compute probabilities using lm_head
        with torch.no_grad():
            logits_3 = self.damo_state.lm_head(h_current)
            logits_2 = self.damo_state.lm_head(h_prev1)
            logits_1 = self.damo_state.lm_head(h_prev2)

            P_3 = F.softmax(logits_3, dim=-1)
            P_2 = F.softmax(logits_2, dim=-1)
            P_1 = F.softmax(logits_1, dim=-1)

            # Probability deltas
            delta_p2 = P_3 - P_2  # current delta
            delta_p1 = P_2 - P_1  # previous delta

        # Update momentum of probability delta
        alpha = self.damo_state.alpha
        if self.damo_state.delta_hidden_states is None:
            self.damo_state.delta_hidden_states = delta_p1
        else:
            # Exponential moving average of probability deltas
            self.damo_state.delta_hidden_states = (
                alpha * self.damo_state.delta_hidden_states +
                (1 - alpha) * delta_p1
            )

        # Compute cosine similarity between current delta and momentum
        cos_sim = compute_batch_cosine_similarity(delta_p2, self.damo_state.delta_hidden_states)

        # Determine if correction should be applied for THIS token
        # Bug fix: This should be per-token decision, not a permanent flag
        apply_correction = cos_sim < self.damo_state.tau

        # Determine beta based on cosine similarity
        beta = self.damo_state.beta2 if apply_correction else self.damo_state.beta1

        # Update hidden states momentum
        if self.damo_state.prev_hidden_states is None:
            self.damo_state.prev_hidden_states = current_increasement
        else:
            self.damo_state.prev_hidden_states = (
                beta * self.damo_state.prev_hidden_states +
                (1 - beta) * current_increasement
            )

        # Apply correction only when cos_sim < tau for current token
        if apply_correction:
            # Official formula: hidden = hidden - current_increasement + prev_hidden_states
            corrected_hidden = hidden_states.clone()
            corrected_hidden[:, -1:, :] = (
                hidden_states[:, -1:, :] -
                current_increasement +
                self.damo_state.prev_hidden_states
            )

            # Update stored hidden states with corrected version
            self.damo_state.previous_hidden[-1] = corrected_hidden.detach()

            if rest:
                return (corrected_hidden,) + rest
            else:
                return corrected_hidden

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

    Official DAMO (ICLR 2025) uses probability-space momentum decoding.
    This requires access to lm_head to compute probabilities at each layer.

    Args:
        model: The mPLUG-Owl2 model
        damo_config: DAMO configuration

    Returns:
        cleanup_fn: Function to call after generation to remove hooks
    """
    # Get lm_head from model for probability computation
    lm_head = None
    if hasattr(model, 'lm_head'):
        lm_head = model.lm_head
    elif hasattr(model, 'model') and hasattr(model.model, 'lm_head'):
        lm_head = model.model.lm_head

    if lm_head is None:
        print("[DAMO] Warning: lm_head not found, DAMO may not work correctly")

    damo_state = DAMOState(
        previous_hidden=[],
        aggregator=SoftWeightAggregator(alpha=damo_config.alpha),
        alpha=damo_config.alpha,
        tau=damo_config.tau,
        beta1=damo_config.beta1,
        beta2=damo_config.beta2,
        start_layer=damo_config.start_layer,
        lm_head=lm_head,
    )

    add_damo_hooks(model, damo_state)

    def cleanup():
        """Cleanup function to remove DAMO hooks."""
        remove_damo_hooks(model)
        damo_state.reset()

    return cleanup
