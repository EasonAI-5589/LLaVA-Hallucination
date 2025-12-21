"""
VCD (Visual Contrastive Decoding) for mPLUG-Owl2

Based on CVPR 2024 Highlight paper:
    "Mitigating Object Hallucinations in LVLMs through Visual Contrastive Decoding"

Reference:
    Paper: https://arxiv.org/abs/2311.16922
    GitHub: https://github.com/DAMO-NLP-SG/VCD

Core Formula (Equation 3):
    p_vcd(y | v, v', x) = softmax[(1+α) * logit(y|v,x) - α * logit(y|v',x)]

Adaptive Plausibility Constraint (Equation 4):
    V_head = {y: p(y|v,x) >= β * max_w p(w|v,x)}

Official Hyperparameters (Section 4.1):
    - cd_alpha: 1.0
    - cd_beta: 0.1
    - noise_step: 500 (CHAIR) or 999 (POPE)
    - gamma: 0.1
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import torch

# Reuse noise generation from llava.decode
from llava.decode.vcd_noise import add_diffusion_noise, create_distorted_image


@dataclass
class VCDConfig:
    """
    Configuration for VCD (Visual Contrastive Decoding).

    Official hyperparameters from CVPR 2024 paper (Section 4.1):
        - cd_alpha: 1.0 (contrastive weight)
        - cd_beta: 0.1 (adaptive plausibility threshold)
        - noise_step: 500 (MME, LLaVA-Bench, CHAIR) or 999 (POPE)
        - gamma: 0.1 (noise level per step)
    """
    cd_alpha: float = 1.0      # Section 4.1: α = 1
    cd_beta: float = 0.1       # Section 4.1: β = 0.1
    noise_step: int = 500      # Appendix A: 500 for CHAIR, 999 for POPE
    gamma: float = 0.1         # Equation 2: γ = 0.1
    noise_method: str = "diffusion"


def prepare_vcd_inputs(
    image_tensor: torch.Tensor,
    vcd_config: VCDConfig,
) -> torch.Tensor:
    """
    Prepare distorted image for VCD.

    Args:
        image_tensor: Original image tensor v
        vcd_config: VCD configuration

    Returns:
        Distorted image tensor v'
    """
    distorted_image = create_distorted_image(
        image_tensor,
        noise_step=vcd_config.noise_step,
        gamma=vcd_config.gamma,
        method=vcd_config.noise_method,
    )
    return distorted_image


def vcd_generate(
    model,
    input_ids: torch.Tensor,
    images: torch.Tensor,
    images_cd: torch.Tensor,
    vcd_config: VCDConfig,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: Optional[int] = None,
    do_sample: bool = False,
    stopping_criteria=None,
    pad_token_id: Optional[int] = None,
    **kwargs,
) -> torch.Tensor:
    """
    Generate text using Visual Contrastive Decoding for mPLUG-Owl2.

    This implements the VCD formula by running dual forward passes:
    - Original image: logit(y|v,x)
    - Distorted image: logit(y|v',x)

    Args:
        model: The mPLUG-Owl2 model
        input_ids: Input token IDs
        images: Original image tensor v
        images_cd: Distorted image tensor v' (from prepare_vcd_inputs)
        vcd_config: VCD configuration
        attention_mask: Attention mask
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold
        top_k: Top-k sampling (optional)
        do_sample: Whether to sample (True) or greedy decode (False)
        stopping_criteria: Stopping criteria for generation
        pad_token_id: Pad token ID

    Returns:
        Generated token IDs
    """
    device = input_ids.device
    batch_size = input_ids.shape[0]

    # Initialize
    generated_ids = input_ids.clone()
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=device)

    # Get EOS token ID
    eos_token_id = model.config.eos_token_id
    if isinstance(eos_token_id, list):
        eos_token_id = eos_token_id[0]

    if pad_token_id is None:
        pad_token_id = eos_token_id

    for step in range(max_new_tokens):
        # Forward pass with original image
        with torch.no_grad():
            outputs = model(
                input_ids=generated_ids,
                images=images,
                use_cache=False,
            )
            logits = outputs.logits[:, -1, :]

            # Forward pass with distorted image
            outputs_cd = model(
                input_ids=generated_ids,
                images=images_cd,
                use_cache=False,
            )
            logits_cd = outputs_cd.logits[:, -1, :]

        # Apply VCD formula: (1+α) * logit(v) - α * logit(v')
        alpha = vcd_config.cd_alpha
        vcd_logits = (1 + alpha) * logits - alpha * logits_cd

        # Apply adaptive plausibility constraint (Equation 4)
        if vcd_config.cd_beta > 0:
            beta = vcd_config.cd_beta
            cutoff = torch.log(torch.tensor(beta, device=device)) + \
                     logits.max(dim=-1, keepdim=True).values
            mask = logits < cutoff
            vcd_logits = vcd_logits.masked_fill(mask, float('-inf'))

        # Apply temperature
        if temperature > 0 and temperature != 1.0:
            vcd_logits = vcd_logits / temperature

        # Apply top-k filtering
        if top_k is not None and top_k > 0:
            indices_to_remove = vcd_logits < torch.topk(vcd_logits, top_k)[0][..., -1, None]
            vcd_logits = vcd_logits.masked_fill(indices_to_remove, float('-inf'))

        # Apply top-p (nucleus) filtering
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(vcd_logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            vcd_logits = vcd_logits.masked_fill(indices_to_remove, float('-inf'))

        # Sample or greedy
        if do_sample and temperature > 0:
            probs = torch.softmax(vcd_logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(vcd_logits, dim=-1)

        # Update generated sequence
        next_tokens = next_tokens * unfinished_sequences + \
                      pad_token_id * (1 - unfinished_sequences)
        generated_ids = torch.cat([generated_ids, next_tokens.unsqueeze(-1)], dim=-1)

        # Check for EOS
        unfinished_sequences = unfinished_sequences.mul(
            next_tokens.ne(eos_token_id).long()
        )

        # Check stopping criteria
        if stopping_criteria is not None:
            for criteria in stopping_criteria:
                if criteria(generated_ids, None):
                    unfinished_sequences.zero_()
                    break

        if unfinished_sequences.max() == 0:
            break

    return generated_ids


def apply_vcd_decode(
    model,
    image_tensor: torch.Tensor,
    vcd_config: VCDConfig,
) -> Tuple[torch.Tensor, VCDConfig]:
    """
    Apply VCD decoding setup.

    This function creates the distorted image and returns it along with config.
    The actual VCD decoding is done in vcd_generate().

    Args:
        model: The mPLUG-Owl2 model (not modified)
        image_tensor: Original image tensor
        vcd_config: VCD configuration

    Returns:
        Tuple of (distorted_image, vcd_config)
    """
    distorted_image = prepare_vcd_inputs(image_tensor, vcd_config)
    return distorted_image, vcd_config
