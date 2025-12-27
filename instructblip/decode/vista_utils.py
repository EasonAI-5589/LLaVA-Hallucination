"""
VISTA Decode Utilities for InstructBLIP

VISTA (ICML 2025) - Visual Self-verification Augmentation

Note: VISTA officially supports InstructBLIP according to the paper.
The implementation works on the Vicuna LLM layers.

Optimization: Pre-computed VSV Support
--------------------------------------
The original VISTA implementation computes VSV per-sample, requiring 2x forward
passes per sample. This is slow for large-scale evaluation.

We support pre-computed VSV, which:
1. Pre-computes VSV offline from demo samples (one-time cost)
2. Loads and reuses the same VSV for all samples (O(n) instead of O(2n))
3. Maintains equivalent hallucination reduction (visual direction is generalizable)

Usage:
    # Pre-compute VSV (one-time)
    python -m instructblip.decode.vista_precompute \
        --demo-image-folder /path/to/demo/images \
        --output-file vsv_instructblip.pt

    # Use pre-computed VSV (fast inference)
    bash scripts/instructblip/pope.sh --decode vista --vsv --vsv-precomputed vsv_instructblip.pt

Reference: https://github.com/LzVv123456/VISTA
"""

from dataclasses import dataclass, field
from typing import Optional, Callable
import torch

from .vista_steering import obtain_vsv
from .vista_layers import add_vsv_layers, remove_vsv_layers, add_sla_hook


# InstructBLIP visual token count
INSTRUCTBLIP_VISUAL_TOKEN_NUM = 32


@dataclass
class VISTAConfig:
    """
    Configuration for VISTA decoding.

    Official hyperparameters from ICML 2025 paper:
        - POPE: vsv_lambda=0.01, sla_alpha=0.3, sla_layers="25,30"
        - CHAIR: vsv_lambda=0.17, sla_alpha=0.3, sla_layers="25,30"

    Optimization options:
        - vsv_precomputed: Path to pre-computed VSV file (.pt)
          If provided, skips per-sample VSV computation (2x faster)
    """

    # VSV (Visual Steering Vector) parameters
    use_vsv: bool = False
    vsv_lambda: float = 0.1
    vsv_layers: Optional[str] = None  # e.g., "2,32" or None for all layers
    vsv_precomputed: Optional[str] = None  # Path to pre-computed VSV file

    # SLA (Self-Logits Augmentation) parameters
    use_sla: bool = False
    sla_layers: str = "25,30"  # Early layers for logits computation
    sla_alpha: float = 0.3     # Mix weight for early layer logits

    # Runtime cache (set automatically, do not configure)
    _cached_vsv: Optional[torch.Tensor] = field(default=None, repr=False)


def load_precomputed_vsv(vsv_file: str, device: str = "cuda") -> torch.Tensor:
    """Load pre-computed VSV from file."""
    data = torch.load(vsv_file, map_location=device)
    vsv = data["vsv"]
    metadata = data.get("metadata", {})
    print(f"[VISTA] Loaded pre-computed VSV from {vsv_file}")
    print(f"[VISTA]   Shape: {vsv.shape}, Demos: {metadata.get('num_demos', 'N/A')}")
    return vsv


def apply_vista_decode_instructblip(
    model,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    visual_token_num: int = INSTRUCTBLIP_VISUAL_TOKEN_NUM,
    vista_config: VISTAConfig = None,
) -> Callable:
    """
    Apply VISTA decoding method to InstructBLIP.

    For InstructBLIP:
    - Visual tokens (from Q-Former) are prepended to text embeddings
    - VSV is computed by contrasting with/without visual tokens
    - Works on the Vicuna LLM layers

    Optimization: Pre-computed VSV
    ------------------------------
    If vista_config.vsv_precomputed is set, uses pre-computed VSV instead of
    computing per-sample. This provides ~2x speedup for VSV-enabled runs.

    Args:
        model: The InstructBLIP model (Blip2VicunaInstruct)
        inputs_embeds: Input embeddings [batch, seq_len, hidden_dim]
                       First visual_token_num tokens are visual tokens
        attention_mask: Attention mask
        visual_token_num: Number of visual tokens (default 32 for InstructBLIP)
        vista_config: VISTA configuration

    Returns:
        cleanup_fn: Function to call after generation to cleanup VSV layers
    """
    if vista_config is None:
        vista_config = VISTAConfig()

    # Get the LLM model
    llm_model = model.llm_model

    # Visual tokens are at the beginning (prepended by InstructBLIP)
    img_start_idx = 0
    img_end_idx = visual_token_num

    # Apply VSV
    if vista_config.use_vsv:
        # Check for pre-computed VSV (optimization)
        if vista_config.vsv_precomputed is not None:
            # Load pre-computed VSV (cached after first load)
            if vista_config._cached_vsv is None:
                vista_config._cached_vsv = load_precomputed_vsv(
                    vista_config.vsv_precomputed,
                    device=inputs_embeds.device
                )
            visual_vector = vista_config._cached_vsv
        else:
            # Original per-sample VSV computation (slow)
            # Prepare negative prompt (without visual tokens)
            neg_inputs_embeds = inputs_embeds[:, visual_token_num:, :]
            neg_attention_mask = attention_mask[:, visual_token_num:]

            neg_kwargs = {
                "inputs_embeds": neg_inputs_embeds,
                "attention_mask": neg_attention_mask,
            }

            pos_kwargs = {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
            }

            # Compute VSV on the LLM
            visual_vector, _ = obtain_vsv(llm_model, [[neg_kwargs, pos_kwargs]])

        # Add VSV layers to LLM
        add_vsv_layers(
            llm_model,
            torch.stack([visual_vector], dim=1).to(inputs_embeds.device),
            [vista_config.vsv_lambda],
            tar_layers=vista_config.vsv_layers
        )

    # Apply SLA hook to LLM (modifies forward to apply SLA during generation)
    sla_cleanup = None
    if vista_config.use_sla:
        sla_cleanup = add_sla_hook(
            llm_model,
            sla_layers=vista_config.sla_layers,
            sla_alpha=vista_config.sla_alpha
        )

    def cleanup():
        """Cleanup function to remove VSV layers and SLA hook."""
        if vista_config.use_vsv:
            remove_vsv_layers(llm_model)
        if sla_cleanup is not None:
            sla_cleanup()

    return cleanup
