"""
Layer Aggregator for DAMO (Decoding by Accumulating Activations Momentum)

Implements soft weight aggregation strategies for combining hidden states
from multiple transformer layers.

Reference: DAMO: Decoding by Accumulating Activations Momentum for Mitigating
Hallucinations in Vision-Language Models (ICLR 2025)
"""

import torch
from torch import nn
from typing import List, Optional


class SoftWeightAggregator(nn.Module):
    """
    Aggregates hidden states from multiple layers using soft weighting.

    Supports different weighting strategies:
    - uniform: Equal weights for all layers
    - linear_increase: Linearly increasing weights (later layers weighted more)
    - exponential_increase: Exponentially increasing weights
    - linear_decrease: Linearly decreasing weights (earlier layers weighted more)
    """

    def __init__(self, strategy: str = "exponential_increase"):
        """
        Args:
            strategy: Weighting strategy. One of:
                - "uniform": Equal weights
                - "linear_increase": w_i = i / sum(range(n))
                - "exponential_increase": w_i = 2^i / sum(2^j for j in range(n))
                - "linear_decrease": w_i = (n-i) / sum(range(n))
        """
        super().__init__()
        self.strategy = strategy

    def _compute_weights(self, n: int, device: torch.device) -> torch.Tensor:
        """
        Compute weights for n layers based on the strategy.

        Args:
            n: Number of layers to aggregate
            device: Device for the weight tensor

        Returns:
            Tensor of shape (n,) with normalized weights
        """
        if n == 0:
            return torch.tensor([], device=device)

        if n == 1:
            return torch.tensor([1.0], device=device)

        if self.strategy == "uniform":
            weights = torch.ones(n, device=device)

        elif self.strategy == "linear_increase":
            # Later layers get higher weights: [1, 2, 3, ..., n]
            weights = torch.arange(1, n + 1, dtype=torch.float32, device=device)

        elif self.strategy == "exponential_increase":
            # Exponentially increasing: [2^0, 2^1, 2^2, ..., 2^(n-1)]
            weights = torch.pow(2.0, torch.arange(n, dtype=torch.float32, device=device))

        elif self.strategy == "linear_decrease":
            # Earlier layers get higher weights: [n, n-1, ..., 2, 1]
            weights = torch.arange(n, 0, -1, dtype=torch.float32, device=device)

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        # Normalize to sum to 1
        weights = weights / weights.sum()

        return weights

    def forward(self, hidden_states_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Aggregate hidden states from multiple layers.

        Args:
            hidden_states_list: List of hidden state tensors, each of shape
                (batch_size, seq_len, hidden_dim)

        Returns:
            Aggregated hidden states of shape (batch_size, seq_len, hidden_dim)
        """
        if not hidden_states_list:
            raise ValueError("Cannot aggregate empty list of hidden states")

        if len(hidden_states_list) == 1:
            return hidden_states_list[0]

        # Stack hidden states: (n_layers, batch, seq_len, hidden_dim)
        stacked = torch.stack(hidden_states_list, dim=0)

        # Get weights
        n = len(hidden_states_list)
        weights = self._compute_weights(n, stacked.device)

        # Reshape weights for broadcasting: (n_layers, 1, 1, 1)
        weights = weights.view(-1, 1, 1, 1)

        # Weighted sum
        aggregated = (stacked * weights).sum(dim=0)

        return aggregated


class MomentumAggregator(nn.Module):
    """
    Alternative aggregator using exponential moving average (momentum).

    This is a simpler approach that maintains a running momentum
    instead of storing all previous hidden states.
    """

    def __init__(self, momentum: float = 0.9):
        """
        Args:
            momentum: Momentum coefficient (0 < momentum < 1)
                Higher values give more weight to accumulated history.
        """
        super().__init__()
        self.momentum = momentum
        self._accumulated = None

    def reset(self):
        """Reset accumulated momentum."""
        self._accumulated = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Update momentum with new hidden states and return accumulated value.

        Args:
            hidden_states: Current layer hidden states (batch, seq_len, hidden_dim)

        Returns:
            Accumulated hidden states
        """
        if self._accumulated is None:
            self._accumulated = hidden_states.clone()
        else:
            self._accumulated = (
                self.momentum * self._accumulated +
                (1 - self.momentum) * hidden_states
            )

        return self._accumulated
