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
# ILD: Import from local modified modeling_llama with iterative latent denoising
from .modeling_llama_ild import ILDLlamaModel
# DCLA: Import from local modified modeling_llama with dynamic cross-layer aggregation
from .modeling_llama_dcla import DCLALlamaModel
# FFN Weaken: Import from local modified modeling_llama with multi-layer FFN weakening
from .modeling_llama_ffn_weaken import FFNWeakenLlamaModel
# SeeMe: Import from local modified modeling_llama with two-stage visual token selection
from .modeling_llama_seeme import SeeMeLlamaModel
# DoLa: Import DoLa decoding mixin for layer contrasting
from .modeling_llama_dola import DoLaDecodingMixin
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


class ILDLlavaLlamaModel(LlavaMetaModel, ILDLlamaModel):
    """
    LLaVA model with ILD (Iterative Latent Denoising) support.

    ILD performs noise-adaptive denoising in hidden state space to mitigate
    omission hallucinations. Uses diffusion-inspired denoising framework.

    Official hyperparameters (from plan):
        critical_layers: [17, 18, 19, 20] (decision-critical layers, 0-indexed)
        denoise_steps: 1 (ILD-1) or 3 (ILD-3)
        base_strength: 0.7
        momentum: 0.9
        noise_threshold: 0.5
    """
    config_class = LlavaLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(ILDLlavaLlamaModel, self).__init__(config)


class DCLALlavaLlamaModel(LlavaMetaModel, DCLALlamaModel):
    """
    LLaVA model with DCLA (Dynamic Cross-Layer Aggregation) support.

    DCLA aggregates hidden states from previous layers using exponential
    weighting and applies consistency-based correction when cosine similarity
    between current layer and aggregated representation is below threshold.

    Hyperparameters:
        tau: Cosine similarity threshold (default: 0.7)
        alpha: Mixing weight for current layer (default: 0.89)
    """
    config_class = LlavaLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(DCLALlavaLlamaModel, self).__init__(config)


class FFNWeakenLlavaLlamaModel(LlavaMetaModel, FFNWeakenLlamaModel):
    """
    LLaVA model with multi-layer FFN Weakening support.

    Based on residual analysis report findings:
    - Layer 16-22 FFN contributions determine Yes/No prediction
    - Layer 18 is the key decision layer (FFN ≈ -3 → Yes, FFN ≈ -40 → No)
    - Omission hallucination: FFN over-corrects

    This model uses modified decoder layers that precisely weaken only FFN output,
    leaving Attention contribution unchanged.

    Architecture:
        Standard: h = h + attn(h) + ffn(h)
        Modified: h = h + attn(h) + (1-s) * ffn(h)

    Hyperparameters (via ffn_weaken_params dict):
        layers: List of layer indices (default: [16, 17, 18, 19, 20, 21, 22])
        strength: Base weakening strength (default: 0.5)
        layer_weights: Per-layer weight multipliers (default: {18: 1.2})
    """
    config_class = LlavaLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(FFNWeakenLlavaLlamaModel, self).__init__(config)


class SeeMeLlavaLlamaModel(LlavaMetaModel, SeeMeLlamaModel):
    """
    LLaVA model with SeeMe two-stage visual token selection and fusion.

    SeeMe performs efficient visual token compression through:
    1. Stage 1: Attention-based selection of important visual tokens
    2. Token Fusion: Merge similar tokens via cosine similarity
    3. Stage 2: Cross-attention based selection from fused tokens

    Reference: ICML 2026 SeeMe paper

    Hyperparameters (via seeme_params dict):
        K: Layer index for token selection (default: 14)
        retain_ratio: Ratio of visual tokens to retain in stage 1 (default: 0.05)
        top_k: Number of neighbors for token fusion (default: 2)
        select_n: Number of fused tokens to select in stage 2 (default: 54)
        attention_mode: "text_image" (default), "cls", or "last_token"
    """
    config_class = LlavaLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(SeeMeLlavaLlamaModel, self).__init__(config)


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
        elif pruning_method == "dcla":
            print(f"Use DCLA (Dynamic Cross-Layer Aggregation)!")
            self.model = DCLALlavaLlamaModel(config)
        elif pruning_method == "ffn_weaken":
            print(f"Use FFN Weaken (Multi-layer FFN Weakening)!")
            self.model = FFNWeakenLlavaLlamaModel(config)
        elif pruning_method == "seeme":
            print(f"Use SeeMe (Two-stage visual token selection and fusion)!")
            self.model = SeeMeLlavaLlamaModel(config)
        elif pruning_method == "dola":
            print(f"Use DoLa (Decoding by Contrasting Layers)!")
            # DoLa uses standard model architecture with special decoding
            self.model = LlavaLlamaModel(config)
            self._use_dola = True
            # Mix in DoLa decoding methods
            self._relative_top_filter = DoLaDecodingMixin._relative_top_filter.__get__(self, type(self))
            self.dola_greedy_decode = DoLaDecodingMixin.dola_greedy_decode.__get__(self, type(self))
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

        # Check if DCLA (Dynamic Cross-Layer Aggregation) is enabled
        use_dcla = isinstance(self.model, DCLALlavaLlamaModel)

        # Check if FFN Weaken (Multi-layer FFN Weakening) is enabled
        use_ffn_weaken = isinstance(self.model, FFNWeakenLlavaLlamaModel)

        # Check if SeeMe (Two-stage visual token selection) is enabled
        use_seeme = isinstance(self.model, SeeMeLlavaLlamaModel)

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

        # Pass DCLA params to DCLA model for dynamic cross-layer aggregation
        if use_dcla:
            # Pass DCLA hyperparameters from model attributes (set by model_chair.py)
            model_kwargs['dcla_params'] = getattr(self, 'dcla_params', {})

        # Pass FFN Weaken params to FFN Weaken model for multi-layer FFN weakening
        if use_ffn_weaken:
            # Pass FFN Weaken hyperparameters from model attributes (set by model_chair.py)
            model_kwargs['ffn_weaken_params'] = getattr(self, 'ffn_weaken_params', {})

        # Pass SeeMe params to SeeMe model for two-stage visual token selection
        if use_seeme:
            # Pass SeeMe hyperparameters from model attributes
            model_kwargs['seeme_params'] = getattr(self, 'seeme_params', {})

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
        # SeeMe parameters
        K = kwargs.pop("K", None)
        top_k = kwargs.pop("top_k", None)
        select_n = kwargs.pop("select_n", None)
        retain_ratio = kwargs.pop("retain_ratio", None)
        if K is not None and retain_ratio is not None:
            # Add parameter to model configuration
            self.config.K = K
            self.config.retain_ratio = retain_ratio
            self.config.top_k = top_k
            self.config.select_n = select_n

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

        # Check if using DoLa decoding
        if hasattr(self, '_use_dola') and self._use_dola:
            # DoLa uses custom greedy decoding with layer contrasting
            # Extract max_new_tokens and prepare for dola_greedy_decode
            max_new_tokens = kwargs.pop('max_new_tokens', 128)
            max_length = inputs_embeds.shape[1] + max_new_tokens

            output_ids = self.dola_greedy_decode(
                input_ids=inputs,  # Will be ignored since we pass inputs_embeds
                max_length=max_length,
                pad_token_id=self.config.pad_token_id,
                eos_token_id=self.config.eos_token_id,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **kwargs
            )
            return output_ids, visual_token_num
        else:
            # Standard generation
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
