"""
ILD (Iterative Latent Denoising) configuration and utilities.

Provides configuration class for ILD parameters used in hallucination mitigation.
"""


class ILDConfig:
    """
    Configuration for Iterative Latent Denoising (ILD).

    ILD applies diffusion-inspired denoising in hidden state space to mitigate
    omission hallucinations in Vision-Language Models.

    Attributes:
        critical_layers (list): Layer indices (0-indexed) where denoising is applied.
                               Default: [17, 18, 19, 20] for LLaVA-7B (32 layers total)
        denoise_steps (int): Number of iterative denoising steps.
                            1 = ILD-1 (one-shot adaptive)
                            3 = ILD-3 (iterative multi-step)
                            Default: 1
        base_strength (float): Base denoising strength in [0, 1].
                              Higher = stronger correction, lower = more conservative.
                              Default: 0.7
        momentum (float): EMA momentum for trend estimation in [0, 1].
                         Higher = smoother trend, lower = more reactive.
                         Default: 0.9
        noise_threshold (float): Minimum magnitude ratio for noise detection.
                                Higher = less sensitive (fewer corrections)
                                Lower = more sensitive (more corrections)
                                Default: 0.5

    Example:
        >>> config = ILDConfig(denoise_steps=3, base_strength=0.7)
        >>> config_dict = config.to_dict()
    """

    def __init__(
        self,
        critical_layers=None,
        denoise_steps=1,
        base_strength=0.7,
        momentum=0.9,
        noise_threshold=0.5,
    ):
        """
        Initialize ILD configuration.

        Args:
            critical_layers: List of layer indices (0-indexed) for denoising.
                           If None, defaults to [17, 18, 19, 20]
            denoise_steps: Number of denoising iterations (1 or 3)
            base_strength: Base denoising strength [0, 1]
            momentum: EMA momentum [0, 1]
            noise_threshold: Noise detection threshold [0, 1]
        """
        self.critical_layers = critical_layers if critical_layers is not None else [17, 18, 19, 20]
        self.denoise_steps = denoise_steps
        self.base_strength = base_strength
        self.momentum = momentum
        self.noise_threshold = noise_threshold

        # Validate parameters
        assert isinstance(self.critical_layers, list), "critical_layers must be a list"
        assert all(isinstance(x, int) and x >= 0 for x in self.critical_layers), \
            "critical_layers must contain non-negative integers"
        assert self.denoise_steps in [1, 2, 3, 5], \
            f"denoise_steps must be 1, 2, 3, or 5, got {self.denoise_steps}"
        assert 0 <= self.base_strength <= 1, \
            f"base_strength must be in [0, 1], got {self.base_strength}"
        assert 0 <= self.momentum <= 1, \
            f"momentum must be in [0, 1], got {self.momentum}"
        assert 0 <= self.noise_threshold <= 1, \
            f"noise_threshold must be in [0, 1], got {self.noise_threshold}"

    def to_dict(self):
        """Convert config to dictionary."""
        return {
            'critical_layers': self.critical_layers,
            'denoise_steps': self.denoise_steps,
            'base_strength': self.base_strength,
            'momentum': self.momentum,
            'noise_threshold': self.noise_threshold,
        }

    def __repr__(self):
        """String representation."""
        return (
            f"ILDConfig("
            f"critical_layers={self.critical_layers}, "
            f"denoise_steps={self.denoise_steps}, "
            f"base_strength={self.base_strength}, "
            f"momentum={self.momentum}, "
            f"noise_threshold={self.noise_threshold})"
        )


# Default configurations for different scenarios
ILD_POPE_CONFIG = ILDConfig(
    critical_layers=[17, 18, 19, 20],
    denoise_steps=1,  # ILD-1 for efficiency
    base_strength=0.7,
    momentum=0.9,
    noise_threshold=0.5,
)

ILD_CHAIR_CONFIG = ILDConfig(
    critical_layers=[17, 18, 19, 20],
    denoise_steps=3,  # ILD-3 for better quality
    base_strength=0.7,
    momentum=0.9,
    noise_threshold=0.5,
)

ILD_MME_CONFIG = ILDConfig(
    critical_layers=[17, 18, 19, 20],
    denoise_steps=1,  # ILD-1 for efficiency
    base_strength=0.7,
    momentum=0.9,
    noise_threshold=0.5,
)
