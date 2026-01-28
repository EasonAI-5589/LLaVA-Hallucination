"""
VCD Utilities - Visual Contrastive Decoding

This module implements the Visual Contrastive Decoding method for reducing
hallucinations in Large Vision-Language Models.

Based on CVPR 2024 Highlight paper:
    "Mitigating Object Hallucinations in LVLMs through Visual Contrastive Decoding"

Reference:
    Paper: https://arxiv.org/abs/2311.16922
    GitHub: https://github.com/DAMO-NLP-SG/VCD

Core Formula (Equation 3):
    p_vcd(y | v, v', x) = softmax[(1+α) * logit(y|v,x) - α * logit(y|v',x)]

Adaptive Plausibility Constraint (Equation 4):
    V_head = {y: p(y|v,x) >= β * max_w p(w|v,x)}
    Tokens outside V_head are masked to prevent implausible generations.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Callable
import torch
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

from .vcd_noise import create_distorted_image


@dataclass
class VCDConfig:
    """
    Configuration for VCD (Visual Contrastive Decoding).

    Official hyperparameters from CVPR 2024 paper (Section 4.1):
        - cd_alpha: 1.0 (contrastive weight)
        - cd_beta: 0.1 (adaptive plausibility threshold)
        - noise_step: 500 (MME, LLaVA-Bench) or 999 (POPE)
        - gamma: 0.1 (noise level per step)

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
    noise_step: int = 500      # Appendix A: 500 for MME/LLaVA-Bench, 999 for POPE
    gamma: float = 0.1         # Equation 2: γ = 0.1
    noise_method: str = "diffusion"


class VCDLogitsProcessor(LogitsProcessor):
    """
    Logits processor for Visual Contrastive Decoding.

    This processor implements the VCD formula by contrasting logits from
    original and distorted image inputs during token generation.

    The processor requires a callback to compute logits with the distorted image,
    which is set up by the apply_vcd_decode function.
    """

    def __init__(
        self,
        model,
        distorted_image: torch.Tensor,
        vcd_config: VCDConfig,
        input_ids_for_cd: Optional[torch.Tensor] = None,
    ):
        """
        Initialize VCD logits processor.

        Args:
            model: The LLaVA model
            distorted_image: Pre-computed distorted image tensor v'
            vcd_config: VCD configuration
            input_ids_for_cd: Input IDs for contrastive forward (without image token expansion)
        """
        self.model = model
        self.distorted_image = distorted_image
        self.config = vcd_config
        self.input_ids_for_cd = input_ids_for_cd

        # Cache for the last computed CD logits
        self._cached_cd_logits = None
        self._cached_step = -1

    def __call__(
        self,
        input_ids: torch.Tensor,
        scores: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply VCD to the logits.

        Args:
            input_ids: Current input IDs (batch_size, seq_len)
            scores: Logits from the original forward pass (batch_size, vocab_size)

        Returns:
            Modified logits after applying VCD formula
        """
        # Get logits with distorted image
        # Note: We need to do a forward pass with the distorted image
        # This is the key overhead of VCD (2x forward per token)
        cd_logits = self._compute_cd_logits(input_ids)

        if cd_logits is None:
            return scores

        # Apply VCD formula: (1+α) * logit(y|v,x) - α * logit(y|v',x)
        alpha = self.config.cd_alpha
        vcd_logits = (1 + alpha) * scores - alpha * cd_logits

        # Apply adaptive plausibility constraint (Equation 4)
        if self.config.cd_beta > 0:
            vcd_logits = self._apply_plausibility_constraint(scores, vcd_logits)

        return vcd_logits

    def _compute_cd_logits(self, input_ids: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Compute logits with the distorted image.

        This performs an additional forward pass with the distorted image v'.
        """
        if self.distorted_image is None:
            return None

        # Use model's forward to get logits with distorted image
        with torch.no_grad():
            # We need to use the same input_ids but with distorted image
            outputs = self.model(
                input_ids=input_ids,
                images=self.distorted_image,
                use_cache=False,
            )
            # Get logits for the last token
            cd_logits = outputs.logits[:, -1, :]

        return cd_logits

    def _apply_plausibility_constraint(
        self,
        original_logits: torch.Tensor,
        vcd_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply adaptive plausibility constraint (Equation 4).

        Masks tokens that have low probability in the original distribution,
        preventing VCD from promoting implausible tokens.

        V_head = {y: p(y|v,x) >= β * max_w p(w|v,x)}
        """
        beta = self.config.cd_beta

        # Compute cutoff: log(β) + max(logits)
        cutoff = torch.log(torch.tensor(beta, device=original_logits.device)) + \
                 original_logits.max(dim=-1, keepdim=True).values

        # Mask tokens below cutoff
        mask = original_logits < cutoff
        vcd_logits = vcd_logits.masked_fill(mask, float('-inf'))

        return vcd_logits


def prepare_vcd_inputs(
    image_tensor: torch.Tensor,
    vcd_config: VCDConfig,
) -> torch.Tensor:
    """
    Prepare distorted image for VCD.

    This function creates the distorted visual input v' used in contrastive decoding.
    Should be called once before generation starts.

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


def apply_vcd_decode(
    model,
    image_tensor: torch.Tensor,
    vcd_config: VCDConfig,
) -> Tuple[torch.Tensor, LogitsProcessorList]:
    """
    Apply VCD decoding to the model.

    This function:
    1. Creates a distorted version of the input image
    2. Returns a LogitsProcessorList with VCDLogitsProcessor

    Args:
        model: The LLaVA model
        image_tensor: Original image tensor
        vcd_config: VCD configuration

    Returns:
        Tuple of (distorted_image, logits_processor_list)

    Usage:
        distorted_image, vcd_processors = apply_vcd_decode(model, image_tensor, vcd_config)
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            images_cd=distorted_image,  # For VCD
            logits_processor=vcd_processors,
        )
    """
    # Create distorted image
    distorted_image = prepare_vcd_inputs(image_tensor, vcd_config)

    # Create logits processor
    vcd_processor = VCDLogitsProcessor(
        model=model,
        distorted_image=distorted_image,
        vcd_config=vcd_config,
    )

    return distorted_image, LogitsProcessorList([vcd_processor])


# =============================================================================
# Alternative Implementation: Custom Generate Loop
# =============================================================================
# The LogitsProcessor approach has overhead due to caching issues.
# For better performance, we provide a custom generate function.

def vcd_generate(
    model,
    input_ids: torch.Tensor,
    images: torch.Tensor,
    images_cd: torch.Tensor,
    vcd_config: VCDConfig,
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: Optional[int] = None,
    do_sample: bool = True,
    **kwargs,
) -> torch.Tensor:
    """
    Generate text using Visual Contrastive Decoding.

    This is a custom generation loop that implements VCD more efficiently
    than the LogitsProcessor approach by managing both forward passes directly.

    Args:
        model: The LLaVA model
        input_ids: Input token IDs
        images: Original image tensor v
        images_cd: Distorted image tensor v' (from prepare_vcd_inputs)
        vcd_config: VCD configuration
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold
        top_k: Top-k sampling (optional)
        do_sample: Whether to sample (True) or greedy decode (False)

    Returns:
        Generated token IDs
    """
    device = input_ids.device
    batch_size = input_ids.shape[0]

    # Initialize
    generated_ids = input_ids.clone()
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=device)

    # Latency tracking for VCD (uses CUDA events like model.forward)
    track_latency = getattr(model, 'start_latency', False)
    if track_latency:
        prefill_event_start = torch.cuda.Event(enable_timing=True)
        prefill_event_end = torch.cuda.Event(enable_timing=True)
        decode_event_start = torch.cuda.Event(enable_timing=True)
        decode_event_end = torch.cuda.Event(enable_timing=True)
        vcd_prefill_latency = 0.0
        vcd_decode_latency = 0.0

    # Get EOS token ID
    eos_token_id = model.config.eos_token_id
    if isinstance(eos_token_id, list):
        eos_token_id = eos_token_id[0]

    # Prepare image sizes (assuming square images for simplicity)
    image_sizes = kwargs.get('image_sizes', None)

    for step in range(max_new_tokens):
        # Forward pass with original image
        with torch.no_grad():
            # Start timing for this step (VCD does 2x forward per step)
            if track_latency:
                if step == 0:
                    prefill_event_start.record()
                else:
                    decode_event_start.record()

            outputs = model(
                input_ids=generated_ids,
                images=images,
                image_sizes=image_sizes,
                use_cache=False,
            )
            logits = outputs.logits[:, -1, :]

            # Forward pass with distorted image (contrastive)
            outputs_cd = model(
                input_ids=generated_ids,
                images=images_cd,
                image_sizes=image_sizes,
                use_cache=False,
            )
            logits_cd = outputs_cd.logits[:, -1, :]

            # End timing for this step (includes both forward passes)
            if track_latency:
                if step == 0:
                    prefill_event_end.record()
                    torch.cuda.synchronize()
                    vcd_prefill_latency = prefill_event_start.elapsed_time(prefill_event_end)
                else:
                    decode_event_end.record()
                    torch.cuda.synchronize()
                    vcd_decode_latency += decode_event_start.elapsed_time(decode_event_end)

        # Apply VCD formula: (1+α) * logit(v) - α * logit(v')
        alpha = vcd_config.cd_alpha
        vcd_logits = (1 + alpha) * logits - alpha * logits_cd

        # Apply adaptive plausibility constraint
        if vcd_config.cd_beta > 0:
            beta = vcd_config.cd_beta
            cutoff = torch.log(torch.tensor(beta, device=device)) + \
                     logits.max(dim=-1, keepdim=True).values
            mask = logits < cutoff
            vcd_logits = vcd_logits.masked_fill(mask, float('-inf'))

        # Apply temperature
        if temperature > 0:
            vcd_logits = vcd_logits / temperature

        # Apply top-k filtering
        if top_k is not None and top_k > 0:
            indices_to_remove = vcd_logits < torch.topk(vcd_logits, top_k)[0][..., -1, None]
            vcd_logits = vcd_logits.masked_fill(indices_to_remove, float('-inf'))

        # Apply top-p (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(vcd_logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            vcd_logits = vcd_logits.masked_fill(indices_to_remove, float('-inf'))

        # Sample or greedy
        if do_sample:
            probs = torch.softmax(vcd_logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            next_tokens = torch.argmax(vcd_logits, dim=-1)

        # Update generated sequence
        next_tokens = next_tokens * unfinished_sequences + \
                      eos_token_id * (1 - unfinished_sequences)
        generated_ids = torch.cat([generated_ids, next_tokens.unsqueeze(-1)], dim=-1)

        # Check for EOS
        unfinished_sequences = unfinished_sequences.mul(
            next_tokens.ne(eos_token_id).long()
        )

        if unfinished_sequences.max() == 0:
            break

    # Accumulate latency to model for reporting (use += for cumulative stats)
    if track_latency:
        model.prefill_latency += vcd_prefill_latency
        model.decode_latency += vcd_decode_latency

    return generated_ids
