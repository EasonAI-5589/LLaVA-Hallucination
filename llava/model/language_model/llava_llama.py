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


from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM, \
                         LlamaConfig, LlamaModel, LlamaForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from .modeling_llama_fastv import FastVLlamaModel
from .modeling_llama_fastv_fine import FineFastVLlamaModel
from .modeling_llama_pdrop import PDropLlamaModel
from .modeling_llama_sparsevlm import SparseLlamaModel
# DAMO: Import from local modified modeling_llama with probability-space momentum decoding
from .modeling_llama_damo import LlamaModel as DAMOLlamaModel, LlamaForCausalLM as DAMOLlamaForCausalLM
from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM


class LlavaLlamaConfig(LlamaConfig):
    model_type = "llava_llama"


class LlavaLlamaModel(LlavaMetaModel, LlamaModel):
    config_class = LlavaLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaLlamaModel, self).__init__(config)


class FastVLlavaLlamaModel(LlavaMetaModel, FastVLlamaModel):
    # Alter LlavaLlamaModel to FastVLlavaLlamaModel
    config_class = LlavaLlamaConfig

    def __init__(self, config: LlamaConfig, visual_token_num: int):
        super(FastVLlavaLlamaModel, self).__init__(config, visual_token_num=visual_token_num)


class FineFastVLlavaLlamaModel(LlavaMetaModel, FineFastVLlamaModel):
    # Alter LlavaLlamaModel to FineFastVLlavaLlamaModel
    config_class = LlavaLlamaConfig

    def __init__(self, config: LlamaConfig, visual_token_num: int):
        super(FineFastVLlavaLlamaModel, self).__init__(config, visual_token_num=visual_token_num)


class PDropLlavaLlamaModel(LlavaMetaModel, PDropLlamaModel):
    # Alter LlavaLlamaModel to PDropLlavaLlamaModel
    config_class = LlavaLlamaConfig
    def __init__(self, config: LlamaConfig, visual_token_num: int):
        super(PDropLlavaLlamaModel, self).__init__(config, visual_token_num=visual_token_num)


class SparseLlavaLlamaModel(LlavaMetaModel, SparseLlamaModel):
    # Alter LlavaLlamaModel to SparseLlavaLlamaModel
    config_class = LlavaLlamaConfig
    def __init__(self, config: LlamaConfig, visual_token_num: int):
        super(SparseLlavaLlamaModel, self).__init__(config, visual_token_num=visual_token_num)


class DAMOLlavaLlamaModel(LlavaMetaModel, DAMOLlamaModel):
    """
    LLaVA model with DAMO (Decoding by Accumulating Activations Momentum) support.

    DAMO performs momentum decoding in probability space to mitigate hallucinations.
    Reference: ICLR 2025 paper

    Official hyperparameters (Table 6):
        POPE: alpha=0.7, beta1=0.20, beta2=0.40, tau=-0.30
        CHAIR/MME: alpha=0.7, beta1=0.05, beta2=0.20, tau=-0.30
    """
    config_class = LlavaLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(DAMOLlavaLlamaModel, self).__init__(config)


class ILDLlavaLlamaModel(LlavaMetaModel, LlamaModel):
    """
    LLaVA model with ILD (Iterative Latent Denoising) support.

    ILD performs noise-adaptive denoising in hidden state space to mitigate
    omission hallucinations. Uses diffusion-inspired denoising framework.

    Two modes:
        ILD-1: One-shot adaptive denoising (denoise_steps=1)
        ILD-3: Iterative 3-step denoising (denoise_steps=3)

    Hyperparameters:
        critical_layers: [17, 18, 19, 20] (decision-critical layers)
        denoise_steps: 1 or 3
        base_strength: 0.7
        momentum: 0.9 (EMA for trend estimation)
        noise_threshold: 0.5
    """
    config_class = LlavaLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(ILDLlavaLlamaModel, self).__init__(config)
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

        # Call parent class forward
        from transformers.modeling_outputs import BaseModelOutputWithPast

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
        if use_cache and past_key_values is not None:
            from transformers.cache_utils import Cache, DynamicCache
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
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

        # Attention mask preparation (simplified)
        attention_mask = self._prepare_attention_mask(
            attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
        ) if hasattr(self, '_prepare_attention_mask') else None

        # Decoder layers with ILD
        hidden_states = inputs_embeds
        all_hidden_states = [hidden_states]  # Track all layers for ILD
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        for idx, decoder_layer in enumerate(self.layers):
            if output_attentions:
                all_self_attns += (None,)  # Placeholder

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
            if self.denoiser is not None and (idx + 1) in self.denoiser.critical_layers:
                h_denoised, was_corrected = self.denoiser.iterative_denoise(
                    all_hidden_states + [hidden_states],
                    len(all_hidden_states)  # current layer index
                )

                if was_corrected:
                    hidden_states = h_denoised

            all_hidden_states.append(hidden_states)

            if use_cache and hasattr(layer_outputs, 'past_key_value'):
                next_decoder_cache = layer_outputs.past_key_value

        hidden_states = self.norm(hidden_states)
        all_hidden_states.append(hidden_states)

        # Return
        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, tuple(all_hidden_states), all_self_attns] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=tuple(all_hidden_states) if output_hidden_states else None,
            attentions=all_self_attns,
        )


class LlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaLlamaConfig

    def __init__(self, config, pruning_method=None, visual_token_num=None, **kwargs):
        super(LlamaForCausalLM, self).__init__(config)
        if pruning_method == "fastv":
            print(f"Use FastV!")
            self.model = FastVLlavaLlamaModel(config, visual_token_num)
        elif pruning_method == "fastv+finepruner":
            print(f"Use FineFastV!")
            self.model = FineFastVLlavaLlamaModel(config, visual_token_num)
        elif pruning_method == "pdrop":
            print(f"Use PDrop!")
            self.model = PDropLlavaLlamaModel(config, visual_token_num)
        elif pruning_method == "sparsevlm":
            print(f"Use SparseVLM!")
            self.model = SparseLlavaLlamaModel(config, visual_token_num)
        elif pruning_method == "damo":
            print(f"Use DAMO (probability-space momentum decoding)!")
            self.model = DAMOLlavaLlamaModel(config)
        elif pruning_method == "ild":
            print(f"Use ILD (Iterative Latent Denoising)!")
            self.model = ILDLlavaLlamaModel(config)
        else:
            self.model = LlavaLlamaModel(config)
        
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
                _visual_token_num
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                image_sizes
            )

        # Check if SLA (Self-Logits Augmentation) is enabled
        # If so, we need to handle forward ourselves to apply SLA
        use_sla = hasattr(self, 'logits_aug') and self.logits_aug

        # Check if DAMO (probability-space momentum decoding) is enabled
        # DAMO model requires lm_head to be passed for momentum decoding
        use_damo = isinstance(self.model, DAMOLlavaLlamaModel)

        # Check if ILD (Iterative Latent Denoising) is enabled
        use_ild = isinstance(self.model, ILDLlavaLlamaModel)

        if use_sla:
            # Force output_hidden_states=True for SLA
            output_hidden_states = True

        if use_damo:
            # Force output_hidden_states=True for DAMO (needs hidden states from all layers)
            output_hidden_states = True

        if use_ild:
            # Force output_hidden_states=True for ILD (needs historical hidden states)
            output_hidden_states = True

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Build model kwargs
        model_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        # Pass lm_head and DAMO params to DAMO model for probability-space momentum decoding
        if use_damo:
            model_kwargs['lm_head'] = self.lm_head
            # Pass DAMO hyperparameters from model attributes (set by model_vqa_loader.py)
            model_kwargs['damo_params'] = getattr(self, 'damo_params', {})

        # Call the base model
        outputs = self.model(**model_kwargs)

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        # ============== SLA (Self-Logits Augmentation) ==============
        # VISTA: Mix early layer logits with final layer logits
        # Reference: https://github.com/LzVv123456/VISTA
        if use_sla:
            all_hidden_states = outputs.hidden_states
            # Ignore embedding layer (index 0)
            all_hidden_states = all_hidden_states[1:]

            # Parse layer range from logits_layers (e.g., "25,30")
            s_idx, e_idx = tuple(self.logits_layers.split(','))
            tar_layers = list(range(int(s_idx), int(e_idx) + 1))

            # Compute logits from early layers
            aug_logits = [self.lm_head(all_hidden_states[idx]) for idx in tar_layers]
            # Average logits from target layers
            aug_logits = torch.stack(aug_logits).mean(dim=0)

            # Mix with final logits: alpha * early + (1-alpha) * final
            logits = self.logits_alpha * aug_logits + (1 - self.logits_alpha) * logits
        # ============================================================

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            from torch.nn import CrossEntropyLoss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _,
                visual_token_num
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                image_sizes=image_sizes,
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)
            visual_token_num = 0

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        ), visual_token_num

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            inputs["images"] = images
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        return inputs

AutoConfig.register("llava_llama", LlavaLlamaConfig)
AutoModelForCausalLM.register(LlavaLlamaConfig, LlavaLlamaForCausalLM)
