"""
SeeMe: Two-stage visual token selection and fusion for efficient VLM inference.

This module implements the SeeMe method which performs:
1. Stage 1: Attention-based visual token selection (retain top-k important tokens)
2. Token fusion: Merge similar tokens via cosine similarity
3. Stage 2: Cross-attention based selection from fused tokens

Reference: ICML 2026 SeeMe paper

Hyperparameters:
    K: Layer index for token selection (default: 14)
    retain_ratio: Ratio of visual tokens to retain in stage 1 (default: 0.05)
    top_k: Number of neighbors for token fusion (default: 2)
    select_n: Number of fused tokens to select in stage 2 (default: 54)
"""

import torch
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union
from transformers.models.llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaModel, Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.modeling_outputs import BaseModelOutputWithPast


class SeeMeLlamaModel(LlamaModel):
    """
    LlamaModel with SeeMe two-stage visual token selection and fusion.

    SeeMe reduces visual token count during inference while maintaining
    performance through attention-guided selection and similarity-based fusion.
    """

    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.system_prompt_length = 35

        if config.image_aspect_ratio == "pad":
            self.visual_token_length = 576
            self.anyres = False
        elif config.image_aspect_ratio == "anyres":
            self.visual_token_length = 2880
            self.anyres = True
        else:
            self.visual_token_length = 576
            self.anyres = False

        # SeeMe default hyperparameters
        self.K = 14  # Layer index for selection
        self.retain_ratio = 0.05  # Stage 1 retention ratio
        self.top_k = 2  # Number of neighbors for fusion
        self.select_n = 54  # Number of fused tokens to select in stage 2

        # Attention mode: "text_image" (default) or "cls" or "last_token"
        self.attention_mode = "text_image"

        # Store last attention for selection
        self.last_attention = None

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        seeme_params: Optional[dict] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        # Update SeeMe params if provided
        if seeme_params:
            self.K = seeme_params.get('K', self.K)
            self.retain_ratio = seeme_params.get('retain_ratio', self.retain_ratio)
            self.top_k = seeme_params.get('top_k', self.top_k)
            self.select_n = seeme_params.get('select_n', self.select_n)
            self.attention_mode = seeme_params.get('attention_mode', self.attention_mode)

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                print("`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`...")
                use_cache = False

        past_key_values_length = 0
        if use_cache:
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
            past_key_values_length = past_key_values.get_usable_length(seq_length)

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if self._use_flash_attention_2:
            attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
        elif self._use_sdpa and not output_attentions:
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )
        else:
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
            )

        hidden_states = inputs_embeds

        # Extract visual tokens for later fusion (only during prefill, seq_length > 1)
        sys_prompt_num = self.system_prompt_length
        visual_token_num = self.visual_token_length

        if seq_length > 1 and seq_length > sys_prompt_num + visual_token_num:
            visual_tokens_origin = hidden_states[:, sys_prompt_num:sys_prompt_num + visual_token_num, :]
        else:
            visual_tokens_origin = None

        # Decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_idx = decoder_layer.self_attn.layer_idx
                last_visual_token_index = visual_token_num + sys_prompt_num

                # ============== SeeMe: Two-stage selection at layer K ==============
                if layer_idx == self.K and seq_length > 1 and visual_tokens_origin is not None:
                    device = hidden_states.device
                    attn_mean = self.last_attention.mean(dim=1)[0]

                    # Compute attention scores based on mode
                    if self.attention_mode == "cls":
                        # Use [CLS] token attention: (cls_token → visual_tokens)
                        image_attention_score = attn_mean[last_visual_token_index, sys_prompt_num:last_visual_token_index]
                    elif self.attention_mode == "text_image":
                        # Use cross-modal attention: (text+response → visual_tokens)
                        if last_visual_token_index + 1 < attn_mean.shape[0]:
                            image_attention_score = attn_mean[last_visual_token_index + 1:, sys_prompt_num:last_visual_token_index].mean(dim=0)
                        else:
                            image_attention_score = attn_mean[-1, sys_prompt_num:last_visual_token_index]
                    else:
                        # Use last token attention: (last_token → visual_tokens)
                        image_attention_score = attn_mean[-1, sys_prompt_num:last_visual_token_index]

                    # Stage 1: Select top-k visual tokens
                    num_image_tokens = image_attention_score.shape[0]
                    k = int(visual_token_num * self.retain_ratio)

                    if k <= 0 or k > num_image_tokens:
                        keep_indexs = torch.arange(seq_length, device=device)
                    else:
                        top_idx = image_attention_score.topk(k).indices + sys_prompt_num

                        if last_visual_token_index < seq_length:
                            remaining_idx = torch.arange(last_visual_token_index, seq_length, device=device)
                        else:
                            remaining_idx = torch.tensor([], dtype=torch.long, device=device)

                        keep_indexs = torch.cat([
                            torch.arange(sys_prompt_num, device=device),  # System prompt tokens
                            top_idx,                                       # Top-k visual tokens
                            remaining_idx                                  # Remaining text tokens
                        ])
                        keep_indexs = keep_indexs.sort().values

                    # Apply token selection
                    visual_tokens = hidden_states[:, keep_indexs, :]
                    hidden_states = hidden_states[:, keep_indexs, :]
                    system_tokens = hidden_states[:, :sys_prompt_num, :]

                    # Get text tokens (after visual tokens)
                    visual_selected_len = len(top_idx) if k > 0 and k <= num_image_tokens else visual_token_num
                    text_start_idx = sys_prompt_num + visual_selected_len
                    if text_start_idx < hidden_states.shape[1]:
                        text_tokens = hidden_states[:, text_start_idx:, :]
                    else:
                        text_tokens = hidden_states[:, :0, :]  # Empty tensor

                    # ============== Token Fusion ==============
                    B, orig_k, D = visual_tokens_origin.shape
                    normed = F.normalize(visual_tokens_origin, dim=-1)

                    # Compute similarity matrix
                    sim = torch.matmul(normed, normed.transpose(1, 2))
                    sim = sim.masked_fill(torch.eye(sim.size(-1), device=device).bool(), float('-inf'))

                    # Get top-k neighbors
                    topk_values, topk_idx = sim.topk(k=self.top_k, dim=-1)

                    # Gather neighbor tokens
                    topk_expand = topk_idx.unsqueeze(-1).expand(-1, -1, -1, D)
                    x_exp = visual_tokens_origin.unsqueeze(2).expand(-1, -1, self.top_k, -1)

                    neighbor_tokens = torch.gather(
                        visual_tokens_origin.unsqueeze(1).expand(-1, orig_k, -1, -1),
                        2,
                        topk_expand
                    )

                    # Weighted fusion
                    sim_score = topk_values.unsqueeze(-1).clamp(min=1e-4)
                    alpha = sim_score / (sim_score + 1)

                    fused = alpha * x_exp + (1 - alpha) * neighbor_tokens
                    fused_tokens = fused.reshape(B, orig_k * self.top_k, D)

                    # Combine original and fused tokens
                    visual_combined = torch.cat([visual_tokens_origin, fused_tokens], dim=1)

                    # Rebuild hidden states for stage 2 attention
                    hidden_states = torch.cat([system_tokens, visual_combined, visual_tokens[:, sys_prompt_num:sys_prompt_num + visual_selected_len, :], text_tokens], dim=1)
                    position_ids = torch.arange(0, hidden_states.shape[1], device=device).unsqueeze(0)

                    # ============== Stage 2: Select from fused tokens ==============
                    attn_output, attn_weights, _ = decoder_layer.self_attn(
                        hidden_states=hidden_states,
                        attention_mask=None,
                        position_ids=position_ids,
                        past_key_value=None,
                        output_attentions=True,
                        use_cache=False
                    )

                    # Compute cross-attention scores for fused tokens
                    fused_start = sys_prompt_num
                    fused_end = sys_prompt_num + visual_combined.shape[1]
                    text_query_start = fused_end + visual_selected_len

                    if text_query_start < attn_weights.shape[2]:
                        cross_score = attn_weights[:, :, text_query_start:, fused_start + 1:fused_end].mean(dim=1).mean(dim=1)
                    else:
                        cross_score = attn_weights[:, :, -1:, fused_start + 1:fused_end].mean(dim=1).mean(dim=1)

                    # Select top-n fused tokens
                    actual_select_n = min(self.select_n, cross_score.shape[1])
                    topk_values, topk_idx = cross_score.topk(actual_select_n, dim=1)
                    batch_idx = torch.arange(B, device=device).unsqueeze(-1).expand(B, actual_select_n)
                    selected_tokens = fused_tokens[batch_idx, topk_idx]

                    # Final hidden states: system + selected_fused + visual + text
                    hidden_states = torch.cat([system_tokens, selected_tokens, visual_tokens[:, sys_prompt_num:sys_prompt_num + visual_selected_len, :], text_tokens], dim=1)

                    # Update attention mask and position ids
                    seq_len = hidden_states.shape[1]
                    if attention_mask is not None:
                        attention_mask = torch.ones((1, 1, seq_len, seq_len), device=device, dtype=hidden_states.dtype)
                    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

                # Collect attention at layer K-1 for stage 1 selection
                if layer_idx == self.K - 1 and seq_length > 1:
                    attn_mask = torch.ones((batch_size, seq_length), device=hidden_states.device)
                    attn_mask = _prepare_4d_causal_attention_mask(attn_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length)
                    temp_layer_outputs = decoder_layer(
                        hidden_states,
                        attention_mask=attn_mask,
                        position_ids=position_ids,
                        past_key_value=past_key_values,
                        output_attentions=True,
                        use_cache=use_cache,
                    )
                    self.last_attention = temp_layer_outputs[1]

                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            next_cache = next_decoder_cache.to_legacy_cache() if use_legacy_cache else next_decoder_cache

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
