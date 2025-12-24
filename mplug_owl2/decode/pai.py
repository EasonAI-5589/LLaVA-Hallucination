"""
PAI (Paying More Attention to Image) for mPLUG-Owl2

Adapted for mPLUG-Owl2's MultiwayNetwork architecture.

Reference: "Paying More Attention to Image: A Training-Free Method for
Alleviating Hallucination in LVLMs" (ECCV 2024)

Official hyperparameters:
    --use-attn --alpha 0.2 --use-cfg --gamma 1.1

Components:
1. Attention Intervention: Amplify attention to image tokens
2. CFG (Classifier-Free Guidance): Subtract text-only logits
"""

import math
import types
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


@dataclass
class PAIConfig:
    """Configuration for PAI decoding.

    Official ECCV 2024 paper (Section 5.1):
        - mPLUG-Owl2 (linear projector, 65 tokens): alpha=0.5, gamma=1.1
        - Similar to LLaVA which uses linear projector
    """
    use_attn: bool = True
    alpha: float = 0.5     # Official: 0.5 for linear projector models
    use_cfg: bool = True   # Official: CFG enabled
    gamma: float = 1.1     # Official: 1.1 (Section 5.1)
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
        # Debug: Print once per forward to verify PAI is active
        if not hasattr(self, '_pai_debug_printed'):
            self._pai_debug_printed = True
            print(f"[PAI] Attention modification active: img_range=[{img_start_idx}:{img_end_idx}], alpha={self.alpha}")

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
        use_cfg: Whether CFG mode is enabled (stored for CFGLogitsProcessor to toggle)
        img_start_idx: Start index of image tokens
        img_end_idx: End index of image tokens
    """
    for i in range(start_layer, end_layer):
        model.model.layers[i].self_attn.use_attn = use_attn
        model.model.layers[i].self_attn.alpha = alpha
        # Initialize use_cfg=False so attention modification is applied by default
        # CFGLogitsProcessor will toggle this to True during uncond forward
        model.model.layers[i].self_attn.use_cfg = False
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


class CFGLogitsProcessor(LogitsProcessor):
    """
    Classifier-Free Guidance Logits Processor for PAI.

    Computes: output = gamma * (cond_logits - uncond_logits) + uncond_logits

    This helps reduce "text inertia" by subtracting the text-only predictions.
    """

    def __init__(
        self,
        gamma: float,
        uncond_input_ids: torch.Tensor,
        model,
        start_layer: int = 2,
        end_layer: int = 32,
    ):
        self.gamma = gamma
        self.uncond_input_ids = uncond_input_ids
        self.model = model
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.past_key_values = None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Apply CFG to logits."""
        scores = F.log_softmax(scores, dim=-1)

        if self.gamma == 1.0:
            return scores

        # Set CFG mode to disable attention intervention for uncond forward
        for i in range(self.start_layer, self.end_layer):
            if hasattr(self.model.model.layers[i].self_attn, 'use_cfg'):
                self.model.model.layers[i].self_attn.use_cfg = True

        # Compute unconditional logits (text-only)
        if self.past_key_values is None:
            # First token: use full uncond input
            uncond_out = self.model(self.uncond_input_ids, use_cache=True)
            self.past_key_values = uncond_out.past_key_values
        else:
            # Subsequent tokens: use last token with cache
            uncond_out = self.model(
                input_ids[:, -1:],
                use_cache=True,
                past_key_values=self.past_key_values,
            )
            self.past_key_values = uncond_out.past_key_values

        # Restore attention intervention mode
        for i in range(self.start_layer, self.end_layer):
            if hasattr(self.model.model.layers[i].self_attn, 'use_cfg'):
                self.model.model.layers[i].self_attn.use_cfg = False

        uncond_logits = F.log_softmax(uncond_out.logits[:, -1, :], dim=-1)

        # CFG formula: gamma * (cond - uncond) + uncond
        # With cutoff to prevent extreme values
        cutoff = torch.log(torch.tensor(0.1, device=scores.device)) + scores.max(dim=-1, keepdim=True).values
        out = self.gamma * (scores - uncond_logits) + uncond_logits
        out = out.masked_fill(scores < cutoff, -float("inf"))

        return out


class PAILogitsProcessor(LogitsProcessor):
    """Logits processor that applies PAI attention modification during generation."""

    def __init__(self, model, input_ids, visual_token_num, pai_config: PAIConfig,
                 uncond_input_ids: Optional[torch.Tensor] = None,
                 img_start_idx: Optional[int] = None, img_end_idx: Optional[int] = None):
        self.model = model
        self.pai_config = pai_config
        self.visual_token_num = visual_token_num
        self.original_forwards = {}

        # Use provided image token range or compute default
        if img_start_idx is not None and img_end_idx is not None:
            self.img_start_idx = img_start_idx
            self.img_end_idx = img_end_idx
        else:
            # Fallback: assume image tokens start after BOS
            self.img_start_idx = 1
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

        # CFG processor (if enabled)
        self.cfg_processor = None
        if pai_config.use_cfg and uncond_input_ids is not None:
            self.cfg_processor = CFGLogitsProcessor(
                gamma=pai_config.gamma,
                uncond_input_ids=uncond_input_ids,
                model=model,
                start_layer=pai_config.start_layer,
                end_layer=pai_config.end_layer,
            )

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """LogitsProcessor interface."""
        if self.cfg_processor is not None:
            return self.cfg_processor(input_ids, scores)
        return scores

    def cleanup(self):
        """Restore original forwards after generation."""
        mplug_owl2_restore(
            self.model,
            self.original_forwards,
            self.pai_config.start_layer,
            self.pai_config.end_layer
        )


def compute_image_token_range(input_ids: torch.Tensor, visual_token_num: int):
    """
    Compute the range of image tokens in the input sequence.

    Args:
        input_ids: Input token IDs tensor (batch_size, seq_len)
        visual_token_num: Number of visual tokens (default 65 for mPLUG-Owl2)

    Returns:
        Tuple of (img_start_idx, img_end_idx) or (None, None) if no image token found
    """
    from mplug_owl2.constants import IMAGE_TOKEN_INDEX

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


def apply_pai_decode(model, input_ids, visual_token_num, pai_config: PAIConfig,
                     uncond_input_ids: Optional[torch.Tensor] = None):
    """
    Apply PAI decoding to mPLUG-Owl2.

    Args:
        model: The mPLUG-Owl2 model
        input_ids: Input token IDs (with image)
        visual_token_num: Number of visual tokens (default 65 for mPLUG-Owl2)
        pai_config: PAI configuration
        uncond_input_ids: Input token IDs without image (for CFG), built internally if not provided

    Returns:
        LogitsProcessorList with PAI processor
    """
    from transformers import LogitsProcessorList

    # Compute image token range
    img_start_idx, img_end_idx = compute_image_token_range(input_ids, visual_token_num)

    if img_start_idx is None:
        # No image token found, skip PAI
        return None

    # Build uncond_input_ids internally if CFG is enabled but not provided
    if pai_config.use_cfg and uncond_input_ids is None:
        uncond_input_ids = build_negative_prompt(input_ids, img_start_idx)
        uncond_input_ids = uncond_input_ids.to(input_ids.device)

    processor = PAILogitsProcessor(
        model, input_ids, visual_token_num, pai_config, uncond_input_ids,
        img_start_idx=img_start_idx, img_end_idx=img_end_idx
    )
    return LogitsProcessorList([processor])
