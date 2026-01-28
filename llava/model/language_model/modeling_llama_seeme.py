"""
SeeMe LlamaModel implementation.
Two-stage visual token selection and fusion.

Based on: /mnt/world_foundational_model/kai/seeme
"""

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.models.llama.modeling_llama import LlamaModel
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.modeling_outputs import BaseModelOutputWithPast


class SeeMeLlamaModel(LlamaModel):
    """
    SeeMe: Two-stage visual token selection and fusion.

    Inherits from LlamaModel and overrides forward() to implement:
    1. Stage 1: Select top-k visual tokens based on attention scores
    2. Token fusion: Merge similar tokens
    3. Stage 2: Select top-n fused tokens based on cross-attention
    """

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
        seeme_params: Optional[dict] = None,  # Accept but ignore (params set via config)
        **kwargs,  # Accept any additional kwargs
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # retrieve input_ids and inputs_embeds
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
                print(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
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
            # 2d mask is passed through the layers
            attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
        elif self._use_sdpa and not output_attentions:
            # output_attentions=True can not be supported when using SDPA, and we fall back on
            # the manual implementation that requires a 4D causal mask in all cases.
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )
        else:
            # 4d mask is passed through the layers
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
            )

        # embed positions
        hidden_states = inputs_embeds

        # extract visual tokens slide
        sys_prompt_num = 35
        visual_token_num = 576
        visual_tokens_origin = hidden_states[:, sys_prompt_num:sys_prompt_num+visual_token_num, :]

        # decoder layers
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
                # Define the intermediate layer and retain_ratio
                K = self.config.K
                ratio = self.config.retain_ratio
                top_k = self.config.top_k
                select_n = self.config.select_n

                last_visual_token_index = visual_token_num + 35

                if decoder_layer.self_attn.layer_idx == K and seq_length > 1:
                    device = hidden_states.device
                    attn_mean = self.last_attention.mean(dim=1)[0]

                    # Different options for attention map
                    use_cls_attention = False                   # <-- (cls_token,visual tokens)
                    use_text_image_attention = True             # <-- (text+generated tokens, visual tokens)

                    if use_cls_attention:
                        # Use [CLS] token attention score: (cls token, visual tokens)
                        image_attention_score = attn_mean[last_visual_token_index, 35:last_visual_token_index]
                    elif use_text_image_attention:
                        # Use cross-modal attention score: (text+response tokens, visual tokens)
                        image_attention_score = attn_mean[last_visual_token_index+1: , 35:last_visual_token_index].mean(dim=0)
                    else:
                        # Use last generated token: (last generated token, visual tokens)
                        image_attention_score = attn_mean[-1, 35:last_visual_token_index]

                    # Avoid idx error
                    num_image_tokens = image_attention_score.shape[0]
                    k = int(visual_token_num * ratio)

                    if k <= 0 or k > num_image_tokens:
                        keep_indexs = torch.arange(seq_length, device=device)
                    else:
                        top_idx = image_attention_score.topk(k).indices + 35

                        # To ensure the computation of remaining tokens
                        if last_visual_token_index < seq_length:
                            remaining_idx = torch.arange(last_visual_token_index, seq_length, device=device)
                        else:
                            remaining_idx = torch.tensor([], dtype=torch.long, device=device)

                        keep_indexs = torch.cat([
                            torch.arange(35, device=device),     # system prompt tokens
                            top_idx,                             # top-k image tokens
                            remaining_idx                        # remaining tokens
                        ])
                        keep_indexs = keep_indexs.sort().values

                    visual_tokens = hidden_states[:, keep_indexs, :]
                    hidden_states = hidden_states[:, keep_indexs, :]
                    system_tokens = hidden_states[:, :sys_prompt_num, :]
                    text_tokens = hidden_states[:, sys_prompt_num + visual_tokens.shape[1] + 1:, :]

                    # ====== Merge original visual tokens ======
                    B, k_orig, D = visual_tokens_origin.shape
                    normed = F.normalize(visual_tokens_origin, dim=-1)

                    sim = torch.matmul(normed, normed.transpose(1, 2))

                    sim = sim.masked_fill(torch.eye(sim.size(-1), device=device).bool(), float('-inf'))

                    topk_values, topk_idx = sim.topk(k=top_k, dim=-1)

                    topk_expand = topk_idx.unsqueeze(-1).expand(-1, -1, -1, D)
                    x_exp = visual_tokens_origin.unsqueeze(2).expand(-1, -1, top_k, -1)

                    neighbor_tokens = torch.gather(
                        visual_tokens_origin.unsqueeze(1).expand(-1, k_orig, -1, -1),
                        2,
                        topk_expand
                    )

                    sim_score = topk_values.unsqueeze(-1).clamp(min=1e-4)
                    alpha = sim_score / (sim_score + 1)

                    fused = alpha * x_exp + (1 - alpha) * neighbor_tokens
                    fused_tokens = fused.reshape(B, k_orig * top_k, D)
                    visual_combined = torch.cat([visual_tokens_origin, fused_tokens], dim=1)
                    hidden_states = torch.cat([system_tokens, visual_combined, visual_tokens, text_tokens], dim=1)

                    position_ids = torch.arange(0, hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)

                    # ====== Second selection stage ======
                    attn_output, attn_weights, _ = decoder_layer.self_attn(
                        hidden_states=hidden_states,
                        attention_mask=None,
                        position_ids=position_ids,
                        past_key_value=None,
                        output_attentions=True,
                        use_cache=False
                    )
                    cross_score = attn_weights[:, :, sys_prompt_num+visual_combined.shape[1]+visual_tokens.shape[1]+1:, sys_prompt_num+1:sys_prompt_num+visual_combined.shape[1]].mean(dim=1).mean(dim=1)

                    topk_values, topk_idx = cross_score.topk(select_n, dim=1)
                    batch_idx = torch.arange(B, device=device).unsqueeze(-1).expand(B, select_n)
                    selected_tokens = fused_tokens[batch_idx, topk_idx]
                    hidden_states = torch.cat([system_tokens, selected_tokens, visual_tokens, text_tokens], dim=1)

                    # ====== Update attention_mask & position_ids ======
                    seq_len = hidden_states.shape[1]
                    if attention_mask is not None:
                        attention_mask = torch.ones((1, 1, seq_len, seq_len), device=hidden_states.device, dtype=hidden_states.dtype)
                    position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)

                if decoder_layer.self_attn.layer_idx == K - 1:
                    temp_layer_outputs = decoder_layer(
                        hidden_states,
                        attention_mask=attention_mask,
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

        # add hidden states from the last decoder layer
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
