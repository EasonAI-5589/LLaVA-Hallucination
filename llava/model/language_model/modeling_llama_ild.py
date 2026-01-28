#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

"""
LLaMA Model with Iterative Latent Denoising (ILD) for hallucination mitigation.

ILD performs noise-adaptive denoising in hidden state space to mitigate
omission hallucinations in Vision-Language Models.

Key innovation: Diffusion-inspired denoising with closed-form solution.
"""

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaModel
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)


class ILDLlamaModel(LlamaModel):
    """
    LlamaModel with ILD (Iterative Latent Denoising) support.

    ILD performs noise-adaptive denoising in hidden state space to mitigate
    omission hallucinations. Uses diffusion-inspired denoising framework.

    Two modes:
        ILD-1: One-shot adaptive denoising (denoise_steps=1)
        ILD-3: Iterative 3-step denoising (denoise_steps=3)

    Hyperparameters:
        critical_layers: [17, 18, 19, 20] (decision-critical layers, 0-indexed)
        denoise_steps: 1 or 3
        base_strength: 0.7
        momentum: 0.9 (EMA for trend estimation)
        noise_threshold: 0.5
    """

    def __init__(self, config: LlamaConfig):
        super(ILDLlamaModel, self).__init__(config)
        self.denoiser = None  # Will be set by LlavaLlamaForCausalLM

    def set_denoiser(self, denoiser):
        """Inject ILD denoiser instance."""
        self.denoiser = denoiser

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
        **kwargs,
    ):
        """
        Forward pass with ILD denoising in critical layers.
        """
        # Force output_hidden_states=True for ILD (needs historical states)
        output_hidden_states = True

        # Call parent forward to get base outputs
        # We'll intercept and modify hidden states in the layer loop
        # For simplicity, use a hook-based approach

        # Standard forward preparation
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Standard LlamaModel forward (copied from parent, with ILD insertion)
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        past_key_values_length = 0
        use_legacy_cache = False
        if use_cache:
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
            if past_key_values is not None:
                past_key_values_length = past_key_values.get_usable_length(seq_length)

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length,
                dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # Attention mask preparation (same as LlamaModel)
        if self._use_flash_attention_2:
            # 2d mask is passed through the layers
            attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
        elif self._use_sdpa and not output_attentions:
            # output_attentions=True can not be supported when using SDPA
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

        # Decoder layers with ILD
        hidden_states = inputs_embeds
        all_hidden_states = [hidden_states]  # Track all layers for ILD
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        for idx, decoder_layer in enumerate(self.layers):

            # Standard layer forward
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

            hidden_states = layer_outputs[0]

            # ILD denoising in critical layers
            # critical_layers should be 0-indexed (e.g., [17, 18, 19, 20] for layers 17-20)
            if self.denoiser is not None and idx in self.denoiser.critical_layers:
                h_denoised, was_corrected = self.denoiser.iterative_denoise(
                    all_hidden_states + [hidden_states],
                    len(all_hidden_states),  # h_layers index
                    idx  # actual transformer layer index for stats
                )

                if was_corrected:
                    hidden_states = h_denoised

            all_hidden_states.append(hidden_states)

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns = all_self_attns + (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)
        all_hidden_states.append(hidden_states)

        # Return
        next_cache = None
        if use_cache:
            next_cache = next_decoder_cache.to_legacy_cache() if use_legacy_cache else next_decoder_cache

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, tuple(all_hidden_states), all_self_attns] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=tuple(all_hidden_states) if output_hidden_states else None,
            attentions=all_self_attns,
        )
