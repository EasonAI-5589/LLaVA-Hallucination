"""
PAI (Paying More Attention to Image) - Attention Intervention Module

Reference: "Paying More Attention to Image: A Training-Free Method for
Alleviating Hallucination in LVLMs" (ECCV 2024)

This module modifies the attention mechanism to enhance image token attention weights
before softmax, helping reduce hallucination in vision-language models.
"""

import math
import types
from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def llama_new_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    modality_indicators: Optional[torch.Tensor] = None,  # For mPLUG-Owl2 compatibility
    **kwargs,  # Accept additional kwargs for compatibility
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()

    # Check if this is mPLUG-Owl2 with MultiwayNetwork (needs modality_indicators for k/v proj)
    is_multiway = modality_indicators is not None and hasattr(self.k_proj, 'multiway_id')

    if is_multiway:
        # mPLUG-Owl2 style: q_proj takes only hidden_states, k/v_proj need modality_indicators
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states, modality_indicators)
        value_states = self.v_proj(hidden_states, modality_indicators)
    else:
        # Standard LLaMA style
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

    # Handle GQA (num_key_value_heads may differ from num_heads)
    num_kv_heads = getattr(self, 'num_key_value_heads', self.num_heads)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, num_kv_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, num_kv_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        # Handle both old tuple-style and new DynamicCache style
        if hasattr(past_key_value, 'get_usable_length'):
            if self.layer_idx is None:
                raise ValueError(
                    f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                    "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                    "with a layer index."
                )
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
        else:
            # Old tuple style cache
            kv_seq_len += past_key_value[0].shape[-2]

    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin, position_ids
    )

    # Track whether we're using old-style tuple cache
    use_tuple_cache = past_key_value is not None and not hasattr(past_key_value, 'update')

    if past_key_value is not None:
        if hasattr(past_key_value, 'update'):
            # New DynamicCache style
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )
        else:
            # Old tuple style cache
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

    # Save key/value states before repeat_kv for cache (for old tuple style)
    if use_cache and use_tuple_cache:
        present_key_value = (key_states, value_states)
    elif use_cache:
        present_key_value = past_key_value
    else:
        present_key_value = None

    # Apply repeat_kv for GQA if needed
    if num_kv_heads != self.num_heads:
        num_key_value_groups = self.num_heads // num_kv_heads
        key_states = key_states.unsqueeze(2).expand(-1, -1, num_key_value_groups, -1, -1).reshape(bsz, self.num_heads, -1, self.head_dim)
        value_states = value_states.unsqueeze(2).expand(-1, -1, num_key_value_groups, -1, -1).reshape(bsz, self.num_heads, -1, self.head_dim)

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(
        self.head_dim
    )

    # Update kv_seq_len after potential cache concatenation
    kv_seq_len = key_states.shape[-2]

    if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
        raise ValueError(
            f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
            f" {attn_weights.size()}"
        )

    if attention_mask is not None:
        # Handle attention mask size mismatch (common during generation)
        if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
            # Try to slice or expand attention mask to match
            if attention_mask.size(-1) >= kv_seq_len:
                attention_mask = attention_mask[..., :kv_seq_len]
            else:
                # Pad with zeros (no masking) for new positions
                pad_size = kv_seq_len - attention_mask.size(-1)
                attention_mask = torch.nn.functional.pad(attention_mask, (0, pad_size), value=0)
        attn_weights = attn_weights + attention_mask
        attn_weights = torch.max(
            attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
        )

    ### PAI's modification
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
        # Debug: Print once per forward to verify PAI is active
        if not hasattr(self, '_pai_debug_printed'):
            self._pai_debug_printed = True
            print(f"[PAI] Attention modification active: layer={self.layer_idx}, "
                  f"img_range=[{img_start_idx}:{img_end_idx}], alpha={self.alpha}")

        attn_weights[:, :, -1, img_start_idx:img_end_idx] = (
            attn_weights[:, :, -1, img_start_idx:img_end_idx].abs() * self.alpha
            + attn_weights[:, :, -1, img_start_idx:img_end_idx]
        )
    ### PAI's modification

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query_states.dtype
    )

    attn_output = torch.matmul(attn_weights, value_states)

    if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2)
    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, present_key_value


def llama_modify(model, start_layer, end_layer, use_attn, alpha, use_cfg,
                 img_start_idx, img_end_idx):
    """
    Modify the attention mechanism of specified layers in the model.

    Args:
        model: The LLaVA model
        start_layer: Starting layer index for modification
        end_layer: Ending layer index for modification
        use_attn: Whether to enable attention intervention
        alpha: Attention amplification coefficient (default 0.2)
        use_cfg: Whether CFG mode is enabled
        img_start_idx: Start index of image tokens in the sequence
        img_end_idx: End index of image tokens in the sequence
    """
    for i in range(start_layer, end_layer):
        model.model.layers[i].self_attn.use_attn = use_attn
        model.model.layers[i].self_attn.alpha = alpha
        model.model.layers[i].self_attn.use_cfg = use_cfg
        model.model.layers[i].self_attn.img_start_idx = img_start_idx
        model.model.layers[i].self_attn.img_end_idx = img_end_idx
        model.model.layers[i].self_attn.forward = types.MethodType(
            llama_new_forward, model.model.layers[i].self_attn
        )
