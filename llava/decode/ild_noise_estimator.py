"""
Noise Estimator for Iterative Latent Denoising (ILD)

Estimates noise level in transformer latent space by detecting
directional inconsistencies in hidden state trajectories.
"""

import torch
import torch.nn.functional as F


class NoiseEstimator:
    """
    Estimates noise level in latent space based on directional consistency.

    Key insight: Omission hallucinations are characterized by residuals that
    flip the semantic direction (e.g., Yes → No), which can be quantified as noise.
    """

    def __init__(self, d_semantic, momentum=0.9, threshold=0.5):
        """
        Args:
            d_semantic: Semantic direction vector (e.g., Yes-No direction)
            momentum: EMA weight for trend estimation (default: 0.9)
            threshold: Minimum magnitude ratio for noise detection (default: 0.5)
        """
        self.d_semantic = d_semantic
        self.momentum = momentum
        self.threshold = threshold

    def compute_trend(self, h_layers, layer_idx, window=3):
        """
        Compute directional trend using exponential moving average (EMA).

        Inspired by score-based diffusion: trend estimates the "clean" direction
        that hidden states should evolve towards.

        Args:
            h_layers: List of hidden states from layer 0 to layer_idx
            layer_idx: Current layer index
            window: Number of previous layers to consider (default: 3)

        Returns:
            trend: EMA-smoothed projection value indicating expected direction
        """
        if layer_idx < 2:
            # Not enough history, return 0 (neutral)
            return 0.0

        trend = 0.0
        weight_sum = 0.0

        # EMA over previous layers
        start_idx = max(1, layer_idx - window)
        for i in range(start_idx, layer_idx):
            h = h_layers[i]

            # Project onto semantic direction (last token only)
            proj = (h[:, -1, :] @ self.d_semantic).item()

            # EMA weight: more recent layers have higher weight
            weight = self.momentum ** (layer_idx - i - 1)
            trend += weight * proj
            weight_sum += weight

        return trend / (weight_sum + 1e-6)

    def estimate_noise_level(self, h_curr, h_prev, trend):
        """
        Estimate noise level based on deviation from expected trend.

        Noise detection criteria:
        1. Direction flip: residual projection has opposite sign from trend
        2. Magnitude: |residual_proj| > threshold * |trend|

        Args:
            h_curr: Current layer hidden state [batch, seq, hidden]
            h_prev: Previous layer hidden state [batch, seq, hidden]
            trend: Expected directional trend from compute_trend()

        Returns:
            noise_level: Estimated noise magnitude in [0, 1]
            is_noisy: Boolean flag indicating if correction is needed
        """
        # Compute residual (last token only)
        residual = h_curr[:, -1, :] - h_prev[:, -1, :]

        # Project residual onto semantic direction
        residual_proj = (residual @ self.d_semantic).item()

        # Check direction consistency
        if abs(trend) < 1e-6:
            # Trend too weak, no reliable signal
            return 0.0, False

        expected_sign = 1 if trend > 0 else -1
        actual_sign = 1 if residual_proj > 0 else -1

        # Detect direction flip
        direction_flip = (expected_sign != actual_sign)

        # Compute magnitude ratio
        magnitude = abs(residual_proj)
        magnitude_ratio = magnitude / (abs(trend) + 1e-6)

        # Noise detection: flip + magnitude exceeds threshold
        if direction_flip and magnitude_ratio > self.threshold:
            # Noise level: normalized by trend magnitude
            # Higher noise_level → stronger correction needed
            noise_level = min(1.0, magnitude_ratio)
            return noise_level, True
        else:
            return 0.0, False
