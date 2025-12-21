"""
Layer Aggregator for DAMO (Decoding by Accumulating Activations Momentum)

Implements soft weight aggregation for combining hidden states from multiple
transformer layers using exponential decay weighting.

Reference: DAMO: Decoding by Accumulating Activations Momentum for Mitigating
Hallucinations in Vision-Language Models (ICLR 2025)

Official implementation:
    weights[i] = alpha^(n-i-1) for i in range(n)
    This gives higher weights to later layers (closer to current layer)
"""

import torch
from torch import nn
from typing import List


class SoftWeightAggregator(nn.Module):
    """
    Aggregates hidden states from multiple layers using soft weighting.

    Official DAMO paper uses exponential decay with alpha=0.7:
        weights[i] = alpha^(n-i-1)
        For n=5 layers with alpha=0.7:
            weights = [0.7^4, 0.7^3, 0.7^2, 0.7^1, 0.7^0]
                    = [0.2401, 0.343, 0.49, 0.7, 1.0]
        After normalization, later layers have higher weights.
    """

    def __init__(self, alpha: float = 0.7):
        """
        Args:
            alpha: Exponential decay factor (0 < alpha < 1).
                   Default is 0.7 (official DAMO hyperparameter).
                   Higher alpha = faster decay = more focus on recent layers.
        """
        super().__init__()
        self.alpha = alpha

    def _compute_weights(self, n: int, device: torch.device) -> torch.Tensor:
        """
        Compute exponential decay weights for n layers.

        Official formula: weights[i] = alpha^(n-i-1)
        This gives weight 1.0 to the most recent layer and decaying
        weights to earlier layers.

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

        # Official DAMO: weights[i] = alpha^(n-i-1)
        # For i in [0, 1, 2, ..., n-1]:
        #   exponents = [n-1, n-2, ..., 1, 0]
        exponents = torch.arange(n - 1, -1, -1, dtype=torch.float32, device=device)
        weights = torch.pow(self.alpha, exponents)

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

        # Convert to same dtype as hidden states
        weights = weights.to(dtype=stacked.dtype)

        # Reshape weights for broadcasting: (n_layers, 1, 1, 1)
        weights = weights.view(-1, 1, 1, 1)

        # Weighted sum
        aggregated = (stacked * weights).sum(dim=0)

        return aggregated
