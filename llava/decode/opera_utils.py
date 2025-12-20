"""
OPERA Decode Utilities

OPERA: Alleviating Hallucination in Multi-Modal Large Language Models
       via Over-Trust Penalty and Retrospection-Allocation (CVPR 2024 Highlight)

Paper: https://arxiv.org/abs/2311.17911
Code: https://github.com/shikiw/OPERA

This implementation provides a standalone OPERA decoder that does not require
the modified transformers library from the OPERA repository.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .opera_beamsearch import opera_generate


@dataclass
class OPERAConfig:
    """Configuration for OPERA decoding."""

    # OPERA parameters
    scale_factor: float = 50.0       # Scale factor for attention weights
    threshold: int = 15              # Threshold for triggering retrospection (25 for efficient mode)
    num_attn_candidates: int = 5     # Number of candidates to evaluate per step (1 for efficient mode)
    penalty_weights: float = 1.0     # Weight for penalty scores

    # Beam search parameters
    num_beams: int = 5               # Number of beams (must be >= 2)
    max_new_tokens: int = 512        # Maximum new tokens to generate


def compute_key_position(
    input_ids: torch.Tensor,
    image_token_id: int,
    visual_token_num: int,
) -> Dict[str, int]:
    """
    Compute key positions for OPERA decoding.

    Args:
        input_ids: Input token IDs [batch_size, seq_len]
        image_token_id: Token ID for image placeholder
        visual_token_num: Number of visual tokens

    Returns:
        Dict with 'image_start', 'image_end', 'response_start' positions
    """
    # Find image token position
    img_positions = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]

    if len(img_positions) == 0:
        # No image token found, use reasonable defaults
        return {
            "image_start": 1,
            "image_end": 1 + visual_token_num,
            "response_start": input_ids.shape[1] + visual_token_num - 1,
        }

    img_idx = img_positions[0].item()

    # Image tokens replace the placeholder:
    # - image_start: position where image tokens begin
    # - image_end: position where image tokens end
    # - response_start: total tokens in prompt (including image tokens)
    key_position = {
        "image_start": img_idx,
        "image_end": img_idx + visual_token_num,
        "response_start": input_ids.shape[1] + visual_token_num - 1,
    }

    return key_position


def get_opera_generate_kwargs(
    opera_config: OPERAConfig,
    key_position: Dict[str, int],
) -> Dict:
    """
    Get kwargs for calling model.generate with OPERA.

    NOTE: This function returns kwargs for the legacy mode that requires
    modified transformers. For the standalone implementation, use
    run_opera_generate() instead.

    Args:
        opera_config: OPERA configuration
        key_position: Key positions dict from compute_key_position()

    Returns:
        Dict of kwargs for model.generate()
    """
    return {
        "do_sample": False,
        "num_beams": opera_config.num_beams,
        "max_new_tokens": opera_config.max_new_tokens,
        # OPERA specific parameters (requires modified transformers)
        "opera_decoding": True,
        "key_position": key_position,
        "scale_factor": opera_config.scale_factor,
        "threshold": opera_config.threshold,
        "num_attn_candidates": opera_config.num_attn_candidates,
        "penalty_weights": opera_config.penalty_weights,
    }


def run_opera_generate(
    model,
    input_ids: torch.Tensor,
    key_position: Dict[str, int],
    opera_config: OPERAConfig,
    **model_kwargs,
) -> torch.LongTensor:
    """
    Run OPERA generation using the standalone implementation.

    This function uses our standalone OPERA beam search implementation
    and does NOT require the modified transformers library.

    Args:
        model: The language model (LLaVA model)
        input_ids: Input token IDs [batch_size, seq_len]
        key_position: Key positions dict from compute_key_position()
        opera_config: OPERA configuration
        **model_kwargs: Additional kwargs (images, image_sizes, attention_mask, etc.)

    Returns:
        Generated token IDs

    Example:
        >>> key_position = compute_key_position(input_ids, IMAGE_TOKEN_INDEX, 576)
        >>> opera_config = OPERAConfig(scale_factor=50, threshold=15)
        >>> output_ids = run_opera_generate(
        ...     model, input_ids, key_position, opera_config,
        ...     images=image_tensor, image_sizes=image_sizes
        ... )
    """
    return opera_generate(
        model=model,
        input_ids=input_ids,
        key_position=key_position,
        num_beams=opera_config.num_beams,
        max_new_tokens=opera_config.max_new_tokens,
        scale_factor=opera_config.scale_factor,
        threshold=opera_config.threshold,
        num_attn_candidates=opera_config.num_attn_candidates,
        penalty_weights=opera_config.penalty_weights,
        **model_kwargs,
    )


def apply_opera_decode(
    model,
    opera_config: OPERAConfig,
):
    """
    Legacy function for API compatibility.

    OPERA does not require model patching - it uses a custom generation loop.
    This function is kept for API consistency with other decode methods.

    Returns:
        cleanup_fn: No-op cleanup function
    """
    def cleanup():
        """No-op cleanup function."""
        pass

    return cleanup


def check_opera_availability() -> Tuple[bool, str]:
    """
    Check if OPERA is available.

    Returns:
        Tuple of (is_available, message)
    """
    try:
        from .opera_beamsearch import opera_beam_search
        return True, "OPERA standalone implementation is available."
    except ImportError as e:
        return False, f"OPERA import failed: {e}"
