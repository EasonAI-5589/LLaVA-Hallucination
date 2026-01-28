"""
SPIN (Selective Pruning of Image-attending Heads) for hallucination mitigation.

SPIN selectively activates attention heads based on their attention to image tokens,
suppressing heads that don't attend well to visual information.

Core Mechanism:
1. Compute attention scores for each head on image tokens
2. Normalize and softmax to get gates
3. Select top-k heads (routed_head ratio)
4. Scale down unselected heads by small_num_mask

Hyperparameters:
    routed_head: Fraction of heads to activate (default: 0.8)
    small_num_mask: Scaling factor for unselected heads (default: 0.1)
    start_layer: First layer to apply SPIN (default: 0)
    end_layer: Last layer to apply SPIN (default: 32)
"""

import math
import types
from typing import Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


@dataclass
class SPINConfig:
    """Configuration for SPIN decoding."""
    routed_head: float = 0.8  # Fraction of heads to activate
    small_num_mask: float = 0.1  # Scaling factor for unselected heads
    start_layer: int = 0  # First layer to apply SPIN
    end_layer: int = 32  # Last layer to apply SPIN


def spin_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    """Modified LlamaAttention forward with SPIN head selection."""
    bsz, q_len, _ = hidden_states.size()

    # [batch_size, num_heads, seq_len, head_dim]
    query_states = (
        self.q_proj(hidden_states)
        .view(bsz, q_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    key_states = (
        self.k_proj(hidden_states)
        .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        .transpose(1, 2)
    )
    value_states = (
        self.v_proj(hidden_states)
        .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        .transpose(1, 2)
    )

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError(
                f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                "with a layer index."
            )
        kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin, position_ids
    )

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos}
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    # Repeat KV heads if using GQA
    if self.num_key_value_heads != self.num_heads:
        n_rep = self.num_heads // self.num_key_value_heads
        key_states = key_states.repeat_interleave(n_rep, dim=1)
        value_states = value_states.repeat_interleave(n_rep, dim=1)

    # Compute attention weights
    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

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
        attn_weights = torch.max(
            attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min)
        )

    # ----------------- SPIN: Gating with respect to attention weights ---------------------
    if hasattr(self, "use_spin") and self.use_spin:
        num_routed_head = int(self.routed_head * self.num_heads)

        attn_scores = attn_weights.permute(0, 2, 1, 3)  # [B, N, H, N] or [B, 1, H, N]

        if hasattr(self, 'img_start_idx') and hasattr(self, 'img_end_idx'):
            # [B, H, N] -> [B, H]
            attn_scores_headwise = attn_scores[:, -1, :, self.img_start_idx:self.img_end_idx].sum(dim=-1).view(-1, self.num_heads)
        else:
            attn_scores_headwise = attn_scores[:, -1, :, :].sum(dim=-1).view(-1, self.num_heads)

        attn_score_std = attn_scores_headwise.std(dim=1, keepdim=True)  # [B, 1]
        attn_score_norm = attn_scores_headwise / (attn_score_std + 1e-8)  # [B, H]
        gates = F.softmax(attn_score_norm, dim=1)  # [B, H]

        num_tokens, num_experts = gates.shape
        _, indices = torch.topk(gates, k=num_routed_head, dim=1)
        mask = F.one_hot(indices, num_classes=num_experts).sum(dim=1)  # [B, num_experts] = [B, H]

        if self.small_num_mask is not None:
            mask = mask.to(query_states.dtype)
            mask[mask == 0] = self.small_num_mask

        if q_len > 1:
            # For prefill: only apply SPIN to last token
            mask = torch.cat([
                torch.ones((bsz * (q_len - 1), self.num_heads), dtype=query_states.dtype, device=query_states.device),
                mask
            ], dim=0)

        mask = mask.reshape(bsz, q_len, -1)  # [B, N, H]
    else:
        mask = torch.ones((bsz, q_len, self.num_heads), dtype=query_states.dtype, device=query_states.device)
    # ---------------------------------------------------------------------

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)

    if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2)  # [batch_size, seq_len, num_heads, head_dim]

    # ------------- SPIN: Apply head mask -------------
    attn_output = attn_output.reshape(bsz, q_len, self.num_heads, self.head_dim)
    attn_output = torch.einsum("bne,bned->bned", mask, attn_output)
    # -------------------------------------------------

    attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, past_key_value


def apply_spin(model, img_start_idx: int, img_end_idx: int, spin_config: SPINConfig):
    """
    Apply SPIN modification to the model.

    Args:
        model: LLaVA model
        img_start_idx: Start index of image tokens
        img_end_idx: End index of image tokens
        spin_config: SPIN configuration

    Returns:
        cleanup function to remove SPIN modifications
    """
    original_forwards = {}

    for i in range(spin_config.start_layer, min(spin_config.end_layer, len(model.model.layers))):
        attn = model.model.layers[i].self_attn

        # Store original forward
        original_forwards[i] = attn.forward

        # Set SPIN attributes
        attn.img_start_idx = img_start_idx
        attn.img_end_idx = img_end_idx
        attn.routed_head = spin_config.routed_head
        attn.use_spin = True
        attn.small_num_mask = spin_config.small_num_mask

        # Replace forward method
        attn.forward = types.MethodType(spin_attention_forward, attn)

    def cleanup():
        """Remove SPIN modifications."""
        for i, original_forward in original_forwards.items():
            attn = model.model.layers[i].self_attn
            attn.forward = original_forward
            if hasattr(attn, 'use_spin'):
                delattr(attn, 'use_spin')
            if hasattr(attn, 'img_start_idx'):
                delattr(attn, 'img_start_idx')
            if hasattr(attn, 'img_end_idx'):
                delattr(attn, 'img_end_idx')
            if hasattr(attn, 'routed_head'):
                delattr(attn, 'routed_head')
            if hasattr(attn, 'small_num_mask'):
                delattr(attn, 'small_num_mask')

    return cleanup


def update_spin_indices(model, img_start_idx: int, img_end_idx: int, spin_config: SPINConfig):
    """
    Update image token indices for SPIN (called per sample).

    Args:
        model: LLaVA model
        img_start_idx: Start index of image tokens
        img_end_idx: End index of image tokens
        spin_config: SPIN configuration
    """
    for i in range(spin_config.start_layer, min(spin_config.end_layer, len(model.model.layers))):
        attn = model.model.layers[i].self_attn
        if hasattr(attn, 'use_spin') and attn.use_spin:
            attn.img_start_idx = img_start_idx
            attn.img_end_idx = img_end_idx
