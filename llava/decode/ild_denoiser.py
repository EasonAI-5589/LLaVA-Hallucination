"""
Iterative Latent Denoising (ILD) for Hallucination Mitigation

Implements one-shot adaptive denoising (ILD-1) and iterative denoising (ILD-3)
for mitigating omission hallucinations in Vision-Language Models.

Based on diffusion-inspired denoising framework.
"""

import torch
import torch.nn.functional as F
from .ild_noise_estimator import NoiseEstimator


class IterativeLatentDenoiser:
    """
    Diffusion-inspired latent denoising for transformer hidden states.

    Two modes:
    - ILD-1 (denoise_steps=1): One-shot adaptive denoising
    - ILD-3 (denoise_steps=3): Iterative multi-step denoising

    Key innovation: Noise-adaptive strength instead of fixed threshold.
    """

    def __init__(self, model, tokenizer, config):
        """
        Args:
            model: LLaVA model instance (for accessing lm_head)
            tokenizer: Tokenizer (for extracting Yes/No token IDs)
            config: Dict with keys:
                - critical_layers: List of layers to apply denoising (default: [17,18,19,20])
                - denoise_steps: Number of denoising iterations (1 or 3)
                - base_strength: Base denoising strength (default: 0.7)
                - momentum: EMA momentum for trend (default: 0.9)
                - noise_threshold: Detection threshold (default: 0.5)
        """
        self.model = model
        self.critical_layers = config.get('critical_layers', [17, 18, 19, 20])
        self.denoise_steps = config.get('denoise_steps', 1)  # ILD-1 by default
        self.base_strength = config.get('base_strength', 0.7)
        self.momentum = config.get('momentum', 0.9)
        self.noise_threshold = config.get('noise_threshold', 0.5)

        # Compute Yes-No semantic direction
        self._compute_semantic_direction(tokenizer)

        # Initialize noise estimator
        self.noise_estimator = NoiseEstimator(
            self.d_semantic,
            self.momentum,
            self.noise_threshold
        )

        # Debug statistics
        self.stats = {
            'total_samples': 0,
            'corrected_samples': 0,
            'corrections_per_layer': {l: 0 for l in self.critical_layers}
        }

    def _compute_semantic_direction(self, tokenizer):
        """
        Extract Yes-No semantic direction from unembedding matrix.

        This defines the "answer axis" in latent space for binary VQA tasks.
        """
        # Get token IDs
        yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = tokenizer.encode("No", add_special_tokens=False)[0]

        # Extract embedding vectors from lm_head
        W = self.model.lm_head.weight.data  # [vocab_size, hidden_dim]
        v_yes = W[yes_id]
        v_no = W[no_id]

        # Compute Yes-No direction (from No towards Yes)
        self.d_semantic = F.normalize(v_yes - v_no, dim=-1)

        # Store for analysis
        self.yes_id = yes_id
        self.no_id = no_id

    def adaptive_strength(self, noise_level, layer_idx, step=0, total_steps=1):
        """
        Compute adaptive denoising strength.

        Factors:
        1. noise_level: Estimated noise magnitude [0, 1]
        2. layer_idx: Layer position (middle layers use full strength)
        3. step/total_steps: Step decay for iterative denoising (ILD-3 only)

        Returns:
            strength: Denoising strength in [0, 0.95]
        """
        # Layer-adaptive weight
        # Middle critical layers (18, 19) use full strength
        # Boundary layers (17, 20) use slightly reduced strength
        if layer_idx in [18, 19]:
            layer_weight = 1.0
        elif layer_idx in [17, 20]:
            layer_weight = 0.8
        else:
            layer_weight = 0.7  # Outside critical range

        # Step decay for iterative denoising
        # First step: full strength, later steps: gradually reduce
        if total_steps > 1:
            step_decay = 1.0 - step / total_steps
        else:
            step_decay = 1.0  # ILD-1: no decay

        # Combined strength
        strength = self.base_strength * noise_level * layer_weight * step_decay

        # Cap at 0.95 to preserve some information
        return min(0.95, strength)

    def single_step_denoise(self, h, residual, strength):
        """
        Single denoising step using closed-form projection.

        Decomposes residual into parallel and orthogonal components:
        - parallel: component along semantic direction (causes flip)
        - orthogonal: component perpendicular to semantic direction (preserves other info)

        Denoising formula:
            h_denoised = h_prev + (orthogonal + (1 - strength) * parallel)

        Args:
            h: Current hidden state [batch, seq, hidden]
            residual: h - h_prev
            strength: Denoising strength in [0, 1]

        Returns:
            h_denoised: Denoised hidden state
        """
        # Extract last token
        h_token = h[:, -1, :]
        residual_token = residual[:, -1, :]

        # Decompose residual into parallel and orthogonal components
        parallel = (residual_token @ self.d_semantic).unsqueeze(-1) * self.d_semantic
        orthogonal = residual_token - parallel

        # Denoising: reduce harmful parallel component
        denoised_residual = orthogonal + (1 - strength) * parallel

        # Reconstruct hidden state
        h_prev_token = h_token - residual_token
        h_denoised_token = h_prev_token + denoised_residual

        # Update only last token
        h_denoised = h.clone()
        h_denoised[:, -1, :] = h_denoised_token

        return h_denoised

    def iterative_denoise(self, h_layers, layer_idx, actual_layer_idx=None):
        """
        Main denoising function: one-shot (ILD-1) or iterative (ILD-3).

        Args:
            h_layers: List of hidden states from embedding to current layer
            layer_idx: Index into h_layers list (where h_layers[layer_idx] is current layer)
            actual_layer_idx: Actual transformer layer index (0-indexed) for statistics

        Returns:
            h_denoised: Denoised hidden state
            was_corrected: Whether correction was applied
        """
        if layer_idx < 1:
            # Not enough history
            return h_layers[layer_idx], False

        h_curr = h_layers[layer_idx]
        h_prev = h_layers[layer_idx - 1]

        # Step 1: Estimate trend from historical trajectory
        trend = self.noise_estimator.compute_trend(h_layers, layer_idx)

        # Step 2: Estimate noise level
        noise_level, is_noisy = self.noise_estimator.estimate_noise_level(
            h_curr, h_prev, trend
        )

        if not is_noisy:
            # No noise detected, return original
            return h_curr, False

        # Step 3: Iterative denoising
        h = h_curr.clone()
        residual = h - h_prev

        for step in range(self.denoise_steps):
            # Compute adaptive strength for this step
            strength = self.adaptive_strength(
                noise_level,
                layer_idx,
                step,
                self.denoise_steps
            )

            # Single denoising step
            h = self.single_step_denoise(h, residual, strength)

            # Update residual for next iteration
            residual = h - h_prev

            # Early stopping for ILD-3: if noise sufficiently reduced
            if self.denoise_steps > 1 and step < self.denoise_steps - 1:
                new_noise, _ = self.noise_estimator.estimate_noise_level(
                    h, h_prev, trend
                )
                if new_noise < 0.1:
                    # Noise sufficiently reduced, stop early
                    break

        # Update statistics
        self.stats['corrected_samples'] += 1
        if actual_layer_idx is not None and actual_layer_idx in self.stats['corrections_per_layer']:
            self.stats['corrections_per_layer'][actual_layer_idx] += 1

        return h, True

    def get_stats(self):
        """Return denoising statistics for analysis."""
        return {
            'total_samples': self.stats['total_samples'],
            'corrected_samples': self.stats['corrected_samples'],
            'correction_rate': self.stats['corrected_samples'] / max(1, self.stats['total_samples']),
            'corrections_per_layer': self.stats['corrections_per_layer']
        }

    def reset_stats(self):
        """Reset statistics counters."""
        self.stats['total_samples'] = 0
        self.stats['corrected_samples'] = 0
        self.stats['corrections_per_layer'] = {l: 0 for l in self.critical_layers}
