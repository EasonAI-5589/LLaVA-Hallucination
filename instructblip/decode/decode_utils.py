"""
Decoding Strategy Utilities for InstructBLIP

This module provides utilities for different decoding strategies,
including PAI (Paying More Attention to Image) method.

Note: InstructBLIP uses 32 visual tokens from Q-Former instead of
576 tokens in LLaVA (linear projector) or 65 in mPLUG-Owl2 (resampler).
"""

from dataclasses import dataclass
from typing import Optional

import torch
from transformers.generation.logits_process import LogitsProcessorList

from .pai_attention import llama_modify_instructblip
from .pai_cfg import CFGLogitsInstructBLIP


# InstructBLIP visual token count
INSTRUCTBLIP_VISUAL_TOKEN_NUM = 32


@dataclass
class PAIConfig:
    """
    Configuration for PAI (Paying More Attention to Image) decoding method.

    Official hyperparameters from ECCV 2024 paper (Section 5.1):
        - LLaVA (linear projector, 576 tokens): alpha=0.5, gamma=1.1
        - Shikra (linear projector): alpha=0.6, gamma=1.1
        - MiniGPT-4 (resampler, 32 tokens): alpha=0.2, gamma=1.1

    InstructBLIP uses a resampler (Q-Former) with 32 tokens, so we use
    MiniGPT-4's hyperparameters as the default.

    Attributes:
        use_attn: Whether to enable attention intervention (default: True)
        alpha: Attention amplification coefficient (default: 0.2 for resampler)
        use_cfg: Whether to enable CFG logits refinement (default: True)
        gamma: CFG guidance scale (default: 1.1, official)
        start_layer: Starting layer for modification (default: 2)
        end_layer: Ending layer for modification (default: 32)
    """
    use_attn: bool = True
    alpha: float = 0.2   # Official: 0.2 for resampler models like MiniGPT-4/InstructBLIP
    use_cfg: bool = True  # Official: CFG enabled
    gamma: float = 1.1   # Official: 1.1 (Section 5.1)
    start_layer: int = 2
    end_layer: int = 32


def apply_pai_decode_instructblip(
    model,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    visual_token_num: int = INSTRUCTBLIP_VISUAL_TOKEN_NUM,
    pai_config: PAIConfig = None,
) -> Optional[LogitsProcessorList]:
    """
    Apply PAI decoding method to InstructBLIP model.

    This function:
    1. Identifies visual token positions (first 32 tokens in inputs_embeds)
    2. Applies attention intervention via llama_modify_instructblip()
    3. Creates CFG logits processor if enabled

    Args:
        model: The InstructBLIP model (Blip2VicunaInstruct)
        inputs_embeds: Input embeddings [batch, seq_len, hidden_dim]
                       First visual_token_num tokens are visual tokens
        attention_mask: Attention mask
        visual_token_num: Number of visual tokens (default 32 for InstructBLIP)
        pai_config: PAI configuration

    Returns:
        LogitsProcessorList with CFGLogits, or None if CFG is disabled
    """
    if pai_config is None:
        pai_config = PAIConfig()

    # Visual tokens are at the beginning (prepended by InstructBLIP)
    img_start_idx = 0
    img_end_idx = visual_token_num

    # Get the LLM model
    llm_model = model.llm_model

    # Apply attention intervention
    llama_modify_instructblip(
        llm_model,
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
        # Unconditional: text embeddings only (remove visual tokens)
        uncond_embeds = inputs_embeds[:, visual_token_num:, :]
        uncond_attn_mask = attention_mask[:, visual_token_num:]

        cfg_processor = CFGLogitsInstructBLIP(
            pai_config.gamma,
            uncond_embeds.to(inputs_embeds.device),
            uncond_attn_mask.to(attention_mask.device),
            llm_model,
            start_layer=pai_config.start_layer,
            end_layer=pai_config.end_layer,
        )
        return LogitsProcessorList([cfg_processor])

    return None


def reset_pai_decode_instructblip(model, pai_config: PAIConfig = None):
    """
    Reset PAI modifications on the InstructBLIP model.

    Call this after generation to restore original attention behavior.

    Args:
        model: The InstructBLIP model
        pai_config: PAI configuration (for layer range)
    """
    if pai_config is None:
        pai_config = PAIConfig()

    llm_model = model.llm_model

    for i in range(pai_config.start_layer, pai_config.end_layer):
        layer = llm_model.model.layers[i].self_attn
        if hasattr(layer, 'use_attn'):
            delattr(layer, 'use_attn')
        if hasattr(layer, 'alpha'):
            delattr(layer, 'alpha')
        if hasattr(layer, 'use_cfg'):
            delattr(layer, 'use_cfg')
        if hasattr(layer, 'img_start_idx'):
            delattr(layer, 'img_start_idx')
        if hasattr(layer, 'img_end_idx'):
            delattr(layer, 'img_end_idx')
        if hasattr(layer, '_pai_debug_printed'):
            delattr(layer, '_pai_debug_printed')
