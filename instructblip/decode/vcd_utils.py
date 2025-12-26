"""
VCD Utilities - Visual Contrastive Decoding for InstructBLIP

This module implements the Visual Contrastive Decoding method for reducing
hallucinations in InstructBLIP.

Based on CVPR 2024 Highlight paper:
    "Mitigating Object Hallucinations in LVLMs through Visual Contrastive Decoding"

Reference:
    Paper: https://arxiv.org/abs/2311.16922
    GitHub: https://github.com/DAMO-NLP-SG/VCD

Core Formula (Equation 3):
    p_vcd(y | v, v', x) = softmax[(1+α) * logit(y|v,x) - α * logit(y|v',x)]

For InstructBLIP:
- Distorted image goes through full pipeline: ViT → Q-Former → LLM
- Both original and distorted images produce inputs_embeds for LLM
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import torch
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

from .vcd_noise import add_diffusion_noise, add_gaussian_noise


@dataclass
class VCDConfig:
    """
    Configuration for VCD (Visual Contrastive Decoding).

    Official hyperparameters from CVPR 2024 paper (Section 4.1):
        - cd_alpha: 1.0 (contrastive weight)
        - cd_beta: 0.1 (adaptive plausibility threshold)
        - noise_step: 500 (default, for MME/LLaVA-Bench/CHAIR) or 999 (POPE)
        - gamma: 0.1 (noise level per step)

    IMPORTANT: noise_step varies by benchmark!
        - POPE: noise_step=999 (higher distortion for yes/no questions)
        - CHAIR/MME/LLaVA-Bench: noise_step=500 (moderate distortion)
        - Source: Official VCD GitHub default + code comments in eval scripts

    Attributes:
        cd_alpha: Contrastive decoding weight α (default: 1.0)
                  Controls the strength of contrast between original and distorted logits
        cd_beta: Adaptive plausibility constraint β (default: 0.1)
                 Filters out tokens with probability < β * max_probability
        noise_step: Number of diffusion noise steps (default: 500)
                    Higher = more distortion. Use 999 for POPE benchmark.
        gamma: Noise level per step γ (default: 0.1, from Equation 2)
        noise_method: Method for creating distorted image ("diffusion" or "gaussian")
    """
    cd_alpha: float = 1.0      # Section 4.1: α = 1
    cd_beta: float = 0.1       # Section 4.1: β = 0.1
    noise_step: int = 500      # Default: 500 (CHAIR/MME). Use 999 for POPE.
    gamma: float = 0.1         # Equation 2: γ = 0.1
    noise_method: str = "diffusion"


def create_distorted_image(
    image_tensor: torch.Tensor,
    vcd_config: VCDConfig,
) -> torch.Tensor:
    """
    Create distorted image for VCD.

    Args:
        image_tensor: Original image tensor
        vcd_config: VCD configuration

    Returns:
        Distorted image tensor
    """
    if vcd_config.noise_method == "diffusion":
        return add_diffusion_noise(
            image_tensor,
            noise_step=vcd_config.noise_step,
            gamma=vcd_config.gamma,
        )
    elif vcd_config.noise_method == "gaussian":
        noise_std = vcd_config.noise_step / 100.0
        return add_gaussian_noise(image_tensor, noise_std)
    else:
        raise ValueError(f"Unknown noise method: {vcd_config.noise_method}")


def encode_image_for_vcd(
    model,
    image: torch.Tensor,
    prompt: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Encode image through InstructBLIP pipeline for VCD.

    This runs the image through:
    1. Visual encoder (EVA-ViT)
    2. Q-Former with query tokens
    3. Linear projection to LLM hidden size

    Args:
        model: InstructBLIP model (Blip2VicunaInstruct)
        image: Image tensor (B, C, H, W)
        prompt: Text prompt

    Returns:
        Tuple of (inputs_embeds, attention_mask) for LLM
    """
    bs = image.size(0)
    query_tokens = model.query_tokens.expand(bs, -1, -1)

    # Tokenize prompt for Q-Former if using text input
    if model.qformer_text_input:
        text_Qformer = model.tokenizer(
            [prompt] * bs if isinstance(prompt, str) else prompt,
            padding="longest",
            truncation=True,
            max_length=model.max_txt_len,
            return_tensors="pt",
        ).to(image.device)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(image.device)
        Qformer_atts = torch.cat([query_atts, text_Qformer.attention_mask], dim=1)

    # Encode image through visual encoder
    with model.maybe_autocast():
        image_embeds = model.ln_vision(model.visual_encoder(image))
    image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)

    # Pass through Q-Former
    if model.qformer_text_input:
        query_output = model.Qformer.bert(
            text_Qformer.input_ids,
            attention_mask=Qformer_atts,
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
    else:
        query_output = model.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )

    # Project to LLM hidden size
    inputs_llm = model.llm_proj(query_output.last_hidden_state[:, :query_tokens.size(1), :])
    atts_llm = torch.ones(inputs_llm.size()[:-1], dtype=torch.long).to(image.device)

    # Tokenize prompt for LLM
    llm_tokens = model.llm_tokenizer(
        [prompt] * bs if isinstance(prompt, str) else prompt,
        padding="longest",
        return_tensors="pt"
    ).to(image.device)

    # Combine visual and text embeddings
    with model.maybe_autocast():
        text_embeds = model.llm_model.get_input_embeddings()(llm_tokens.input_ids)
        inputs_embeds = torch.cat([inputs_llm, text_embeds], dim=1)
        attention_mask = torch.cat([atts_llm, llm_tokens.attention_mask], dim=1)

    return inputs_embeds, attention_mask


class VCDLogitsProcessorInstructBLIP(LogitsProcessor):
    """
    Logits processor for Visual Contrastive Decoding on InstructBLIP.

    This processor contrasts logits from original and distorted image inputs.
    """

    def __init__(
        self,
        llm_model,
        distorted_inputs_embeds: torch.Tensor,
        distorted_attention_mask: torch.Tensor,
        vcd_config: VCDConfig,
    ):
        """
        Initialize VCD logits processor.

        Args:
            llm_model: The Vicuna LLM (LlamaForCausalLM)
            distorted_inputs_embeds: Input embeddings from distorted image
            distorted_attention_mask: Attention mask for distorted embeddings
            vcd_config: VCD configuration
        """
        self.llm_model = llm_model
        self.distorted_inputs_embeds = distorted_inputs_embeds
        self.distorted_attention_mask = distorted_attention_mask
        self.config = vcd_config
        self.out = None

    def __call__(
        self,
        input_ids: torch.Tensor,
        scores: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply VCD to the logits.

        Args:
            input_ids: Current input IDs (for getting next token embedding)
            scores: Logits from the original forward pass

        Returns:
            Modified logits after applying VCD formula
        """
        # Compute logits with distorted image embeddings
        if self.out is None:
            self.out = self.llm_model(
                inputs_embeds=self.distorted_inputs_embeds,
                attention_mask=self.distorted_attention_mask,
                use_cache=True,
            )
        else:
            # For subsequent tokens, use cached key-values
            next_token_embed = self.llm_model.get_input_embeddings()(input_ids[:, -1:])
            self.out = self.llm_model(
                inputs_embeds=next_token_embed,
                use_cache=True,
                past_key_values=self.out.past_key_values,
            )

        cd_logits = self.out.logits[:, -1, :]

        # Apply VCD formula: (1+α) * logit(y|v,x) - α * logit(y|v',x)
        alpha = self.config.cd_alpha
        vcd_logits = (1 + alpha) * scores - alpha * cd_logits

        # Apply adaptive plausibility constraint (Equation 4)
        if self.config.cd_beta > 0:
            beta = self.config.cd_beta
            cutoff = torch.log(torch.tensor(beta, device=scores.device)) + \
                     scores.max(dim=-1, keepdim=True).values
            mask = scores < cutoff
            vcd_logits = vcd_logits.masked_fill(mask, float('-inf'))

        return vcd_logits


def apply_vcd_decode_instructblip(
    model,
    image: torch.Tensor,
    prompt: str,
    vcd_config: VCDConfig = None,
) -> Tuple[torch.Tensor, torch.Tensor, LogitsProcessorList]:
    """
    Apply VCD decoding to InstructBLIP model.

    This function:
    1. Creates a distorted version of the input image
    2. Encodes both original and distorted images through InstructBLIP pipeline
    3. Returns a LogitsProcessorList with VCDLogitsProcessor

    Args:
        model: The InstructBLIP model (Blip2VicunaInstruct)
        image: Original image tensor
        prompt: Text prompt
        vcd_config: VCD configuration

    Returns:
        Tuple of (original_inputs_embeds, original_attention_mask, logits_processor_list)
    """
    if vcd_config is None:
        vcd_config = VCDConfig()

    # Create distorted image
    distorted_image = create_distorted_image(image, vcd_config)

    # Encode original image
    original_inputs_embeds, original_attention_mask = encode_image_for_vcd(
        model, image, prompt
    )

    # Encode distorted image
    distorted_inputs_embeds, distorted_attention_mask = encode_image_for_vcd(
        model, distorted_image, prompt
    )

    # Create logits processor
    vcd_processor = VCDLogitsProcessorInstructBLIP(
        llm_model=model.llm_model,
        distorted_inputs_embeds=distorted_inputs_embeds,
        distorted_attention_mask=distorted_attention_mask,
        vcd_config=vcd_config,
    )

    return original_inputs_embeds, original_attention_mask, LogitsProcessorList([vcd_processor])
