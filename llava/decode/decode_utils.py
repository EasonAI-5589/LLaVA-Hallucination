"""
Decoding Strategy Utilities for LLaVA-Hallucination

This module provides utilities for different decoding strategies,
including PAI (Paying More Attention to Image) method.
"""

from dataclasses import dataclass
from typing import Optional

import torch
from transformers.generation.logits_process import LogitsProcessorList

from .pai_attention import llama_modify
from .pai_cfg import CFGLogits
from llava.constants import IMAGE_TOKEN_INDEX


@dataclass
class PAIConfig:
    """
    Configuration for PAI (Paying More Attention to Image) decoding method.

    Official hyperparameters from ECCV 2024 paper (Section 5.1):
        - LLaVA (linear projector, 576 tokens): alpha=0.5, gamma=1.1
        - Shikra (linear projector): alpha=0.6, gamma=1.1
        - Minigpt4 (resampler, 32 tokens): alpha=0.2, gamma=1.1

    Note: use_attn and use_cfg are mutually exclusive in the attention modification.
    When use_cfg=True, attention modification is disabled during CFG forward pass.

    Attributes:
        use_attn: Whether to enable attention intervention (default: True)
        alpha: Attention amplification coefficient (default: 0.5 for LLaVA)
        use_cfg: Whether to enable CFG logits refinement (default: True)
        gamma: CFG guidance scale (default: 1.1, official)
        start_layer: Starting layer for modification (default: 2)
        end_layer: Ending layer for modification (default: 32)
    """
    use_attn: bool = True
    alpha: float = 0.5   # Official: 0.5 for LLaVA (Section 5.1)
    use_cfg: bool = True  # Official: CFG enabled
    gamma: float = 1.1   # Official: 1.1 (Section 5.1)
    start_layer: int = 2
    end_layer: int = 32


def compute_image_token_range(input_ids: torch.Tensor, visual_token_num: int):
    """
    Compute the range of image tokens in the input sequence.

    Args:
        input_ids: Input token IDs tensor (batch_size, seq_len)
        visual_token_num: Number of visual tokens (default 576 for LLaVA 1.5)

    Returns:
        Tuple of (img_start_idx, img_end_idx) or (None, None) if no image token found
    """
    # Find IMAGE_TOKEN_INDEX position
    img_positions = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]

    if len(img_positions) == 0:
        return None, None

    img_start_idx = img_positions[0].item()
    img_end_idx = img_start_idx + visual_token_num

    return img_start_idx, img_end_idx


def build_negative_prompt(input_ids: torch.Tensor, img_start_idx: int):
    """
    Build negative prompt (without image token) for CFG.

    Args:
        input_ids: Original input IDs with IMAGE_TOKEN_INDEX
        img_start_idx: Start index of the image token

    Returns:
        Tensor with image token removed
    """
    neg_prompt = torch.cat([
        input_ids[:, :img_start_idx],
        input_ids[:, img_start_idx + 1:]  # Skip the IMAGE_TOKEN_INDEX
    ], dim=1)
    return neg_prompt


def apply_pai_decode(
    model,
    input_ids: torch.Tensor,
    visual_token_num: int,
    pai_config: PAIConfig,
) -> Optional[LogitsProcessorList]:
    """
    Apply PAI decoding method to the model.

    This function:
    1. Computes image token position in the sequence
    2. Applies attention intervention via llama_modify()
    3. Creates CFG logits processor if enabled

    Args:
        model: The LLaVA model
        input_ids: Input token IDs
        visual_token_num: Number of visual tokens
        pai_config: PAI configuration

    Returns:
        LogitsProcessorList with CFGLogits, or None if CFG is disabled
    """
    # Compute image token range
    img_start_idx, img_end_idx = compute_image_token_range(input_ids, visual_token_num)

    if img_start_idx is None:
        # No image token found, skip PAI
        return None

    # Apply attention intervention
    llama_modify(
        model,
        pai_config.start_layer,
        pai_config.end_layer,
        pai_config.use_attn,
        pai_config.alpha,
        pai_config.use_cfg,
        img_start_idx,
        img_end_idx,
    )

    # Build CFG logits processor if enabled
    if pai_config.use_cfg and pai_config.gamma != 1.0:
        neg_prompt = build_negative_prompt(input_ids, img_start_idx)
        cfg_processor = CFGLogits(
            pai_config.gamma,
            neg_prompt.to(input_ids.device),
            model,
            start_layer=pai_config.start_layer,
            end_layer=pai_config.end_layer,
        )
        return LogitsProcessorList([cfg_processor])

    return None
