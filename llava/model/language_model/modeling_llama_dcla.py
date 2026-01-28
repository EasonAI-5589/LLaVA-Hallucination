"""
DCLA (Dynamic Cross-Layer Aggregation) for LLaMA Model

This module implements DCLA which aggregates hidden states from previous layers
using exponential weighting and applies consistency-based correction.

Key idea:
- Use SoftWeightAggregator to aggregate previous layer hidden states
- If cosine similarity between current layer and aggregated hidden < tau,
  mix current layer with aggregated representation
"""

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import LlamaModel, LlamaConfig
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.cache_utils import Cache, DynamicCache

from .layer_aggregator import SoftWeightAggregator


class DCLALlamaModel(LlamaModel):
    """
    LlamaModel with DCLA (Dynamic Cross-Layer Aggregation) support.

    DCLA aggregates hidden states from previous layers and applies
    consistency-based correction when the current layer output
    deviates significantly from the aggregated representation.

    Parameters:
        tau: Cosine similarity threshold (default: 0.7)
        alpha: Mixing weight for current layer (default: 0.89)
        aggregator_alpha: Exponential weight for aggregator (default: 1.0)
    """

    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        # Initialize DCLA aggregator
        self.aggregator = SoftWeightAggregator(alpha=1.0)
        # DCLA parameters (can be overridden via dcla_params)
        self.dcla_tau = 0.7
        self.dcla_alpha = 0.89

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
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        # Get DCLA parameters from kwargs or use defaults
        dcla_params = kwargs.pop("dcla_params", {})
        tau = dcla_params.get("tau", self.dcla_tau)
        alpha = dcla_params.get("alpha", self.dcla_alpha)
        aggregator_alpha = dcla_params.get("aggregator_alpha", 1.0)

        # Update aggregator alpha if changed
        if self.aggregator.alpha != aggregator_alpha:
            self.aggregator.alpha = aggregator_alpha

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

        # Prepare attention mask
        if self._use_flash_attention_2:
            attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
        elif self._use_sdpa and not output_attentions:
            from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask_for_sdpa
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )
        else:
            from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
            )

        hidden_states = inputs_embeds

        # Decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        # DCLA: Store previous hidden states for aggregation
        previous_hidden = []

        for i, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # DCLA: Compute aggregated hidden states from previous layers
            if i > 0:
                agg_hidden = self.aggregator(previous_hidden)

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
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            # DCLA: Apply consistency-based correction
            if i > 0:
                # Flatten for cosine similarity computation
                flattened_hidden = hidden_states.reshape(hidden_states.size(0), -1)
                flattened_agg = agg_hidden.reshape(agg_hidden.size(0), -1)

                # Compute cosine similarity
                cos_sim = F.cosine_similarity(flattened_agg, flattened_hidden, dim=-1)
                mean_sim = cos_sim.mean().item()

                # If similarity is below threshold, mix with aggregated representation
                if mean_sim < tau:
                    hidden_states = alpha * hidden_states + (1 - alpha) * agg_hidden

            # Store current hidden states for next iteration
            previous_hidden.append(hidden_states)

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # Add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            next_cache = next_decoder_cache.to_legacy_cache() if not isinstance(past_key_values, Cache) else next_decoder_cache

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
