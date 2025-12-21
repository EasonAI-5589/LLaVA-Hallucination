"""
PAI (Paying More Attention to Image) for mPLUG-Owl2

Adapted for mPLUG-Owl2's MultiwayNetwork architecture.

Reference: "Paying More Attention to Image: A Training-Free Method for
Alleviating Hallucination in LVLMs" (ECCV 2024)
"""

import math
import types
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


@dataclass
class PAIConfig:
    """Configuration for PAI decoding."""
    use_attn: bool = True
    alpha: float = 0.2
    use_cfg: bool = False
    gamma: float = 2.0
    start_layer: int = 2
    end_layer: int = 32


def mplug_owl2_pai_forward(
    self,
    hidden_states: torch.Tensor,
    modality_indicators: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    padding_mask: Optional[torch.LongTensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    """
    PAI-modified attention forward for mPLUG-Owl2.

    Supports MultiwayNetwork projections where k/v proj need modality_indicators.
    """
    bsz, q_len, _ = hidden_states.size()

    # mPLUG-Owl2 style: q_proj takes only hidden_states, k/v_proj need modality_indicators
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states, modality_indicators)
    value_states = self.v_proj(hidden_states, modality_indicators)

    # Handle GQA (num_key_value_heads may differ from num_heads)
    num_kv_heads = getattr(self, 'num_key_value_heads', self.num_heads)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, num_kv_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, num_kv_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]

    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

    if past_key_value is not None:
        # Old tuple style cache (mPLUG-Owl2 uses this)
        key_states = torch.cat([past_key_value[0], key_states], dim=2)
        value_states = torch.cat([past_key_value[1], value_states], dim=2)

    past_key_value = (key_states, value_states) if use_cache else None

    # Apply repeat_kv for GQA if needed
    if num_kv_heads != self.num_heads:
        num_key_value_groups = self.num_heads // num_kv_heads
        key_states = key_states.unsqueeze(2).expand(-1, -1, num_key_value_groups, -1, -1)
        key_states = key_states.reshape(bsz, self.num_heads, -1, self.head_dim)
        value_states = value_states.unsqueeze(2).expand(-1, -1, num_key_value_groups, -1, -1)
        value_states = value_states.reshape(bsz, self.num_heads, -1, self.head_dim)

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

    # Update kv_seq_len after cache concatenation
    kv_seq_len = key_states.shape[-2]

    if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
        raise ValueError(
            f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
            f" {attn_weights.size()}"
        )

    if attention_mask is not None:
        if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
            raise ValueError(
                f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
            )
        attn_weights = attn_weights + attention_mask

    ### PAI's modification ###
    if hasattr(self, "use_attn"):
        use_attn = self.use_attn
        img_start_idx = self.img_start_idx
        img_end_idx = self.img_end_idx
    else:
        use_attn = False

    if hasattr(self, "use_cfg"):
        use_cfg = self.use_cfg
    else:
        use_cfg = False

    if use_attn and not use_cfg:
        # Amplify attention to image tokens
        attn_weights[:, :, -1, img_start_idx:img_end_idx] = (
            attn_weights[:, :, -1, img_start_idx:img_end_idx].abs() * self.alpha
            + attn_weights[:, :, -1, img_start_idx:img_end_idx]
        )
    ### End PAI's modification ###

    # Softmax
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)

    if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, past_key_value


def mplug_owl2_modify(model, start_layer, end_layer, use_attn, alpha, use_cfg,
                      img_start_idx, img_end_idx):
    """
    Modify the attention mechanism of specified layers for PAI.

    Args:
        model: The mPLUG-Owl2 model
        start_layer: Starting layer index for modification
        end_layer: Ending layer index for modification
        use_attn: Whether to enable attention intervention
        alpha: Attention amplification coefficient
        use_cfg: Whether CFG mode is enabled
        img_start_idx: Start index of image tokens
        img_end_idx: End index of image tokens
    """
    for i in range(start_layer, end_layer):
        model.model.layers[i].self_attn.use_attn = use_attn
        model.model.layers[i].self_attn.alpha = alpha
        model.model.layers[i].self_attn.use_cfg = use_cfg
        model.model.layers[i].self_attn.img_start_idx = img_start_idx
        model.model.layers[i].self_attn.img_end_idx = img_end_idx
        model.model.layers[i].self_attn.forward = types.MethodType(
            mplug_owl2_pai_forward, model.model.layers[i].self_attn
        )


def mplug_owl2_restore(model, original_forwards, start_layer, end_layer):
    """Restore original attention forward methods."""
    for i in range(start_layer, end_layer):
        if i in original_forwards:
            model.model.layers[i].self_attn.forward = original_forwards[i]
        # Clean up PAI attributes
        for attr in ['use_attn', 'alpha', 'use_cfg', 'img_start_idx', 'img_end_idx']:
            if hasattr(model.model.layers[i].self_attn, attr):
                delattr(model.model.layers[i].self_attn, attr)


class PAILogitsProcessor:
    """Logits processor that applies PAI attention modification during generation."""

    def __init__(self, model, input_ids, visual_token_num, pai_config: PAIConfig):
        self.model = model
        self.pai_config = pai_config
        self.visual_token_num = visual_token_num
        self.original_forwards = {}

        # Find image token position (typically after system prompt)
        # For mPLUG-Owl2, image tokens start after the image token placeholder
        self.img_start_idx = 1  # After BOS
        self.img_end_idx = self.img_start_idx + visual_token_num

        # Save original forwards
        for i in range(pai_config.start_layer, pai_config.end_layer):
            self.original_forwards[i] = model.model.layers[i].self_attn.forward

        # Apply PAI modification
        mplug_owl2_modify(
            model,
            pai_config.start_layer,
            pai_config.end_layer,
            pai_config.use_attn,
            pai_config.alpha,
            pai_config.use_cfg,
            self.img_start_idx,
            self.img_end_idx
        )

    def __call__(self, input_ids, scores):
        """LogitsProcessor interface - just return scores, modification is in attention."""
        return scores

    def cleanup(self):
        """Restore original forwards after generation."""
        mplug_owl2_restore(
            self.model,
            self.original_forwards,
            self.pai_config.start_layer,
            self.pai_config.end_layer
        )


def apply_pai_decode(model, input_ids, visual_token_num, pai_config: PAIConfig):
    """
    Apply PAI decoding to mPLUG-Owl2.

    Args:
        model: The mPLUG-Owl2 model
        input_ids: Input token IDs
        visual_token_num: Number of visual tokens (default 65 for mPLUG-Owl2)
        pai_config: PAI configuration

    Returns:
        LogitsProcessorList with PAI processor
    """
    from transformers import LogitsProcessorList

    processor = PAILogitsProcessor(model, input_ids, visual_token_num, pai_config)
    return LogitsProcessorList([processor])
