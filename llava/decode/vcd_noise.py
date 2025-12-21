"""
VCD Noise Utilities - Distorted Image Generation

This module implements the diffusion-based noise addition for Visual Contrastive Decoding.
Based on Section 3.2 (Equation 2) of the VCD paper (CVPR 2024).

The noise addition follows the forward diffusion process:
    q(v_t | v_{t-1}) = N(v_t; sqrt(1-γ) * v_{t-1}, γ * I)

Reference:
    Paper: "Mitigating Object Hallucinations in LVLMs through Visual Contrastive Decoding"
    GitHub: https://github.com/DAMO-NLP-SG/VCD
"""

import torch
import math
from typing import Optional


def get_diffusion_noise_schedule(
    num_steps: int = 1000,
    gamma: float = 0.1,
    schedule_type: str = "linear",
) -> torch.Tensor:
    """
    Generate the noise schedule for diffusion process.

    Args:
        num_steps: Total number of diffusion steps (T in paper)
        gamma: Base noise level per step (γ in Equation 2)
        schedule_type: Type of schedule ("linear", "cosine", "constant")

    Returns:
        alphas_cumprod: Cumulative product of (1 - γ) at each step
    """
    if schedule_type == "constant":
        # Constant γ at each step
        betas = torch.full((num_steps,), gamma)
    elif schedule_type == "linear":
        # Linear schedule (commonly used in diffusion models)
        betas = torch.linspace(gamma * 0.1, gamma, num_steps)
    elif schedule_type == "cosine":
        # Cosine schedule for smoother noise addition
        steps = torch.linspace(0, num_steps, num_steps + 1)
        alphas_cumprod = torch.cos(((steps / num_steps) + 0.008) / 1.008 * math.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, 0.0001, 0.9999)
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")

    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    return alphas_cumprod


def add_diffusion_noise(
    image_tensor: torch.Tensor,
    noise_step: int,
    gamma: float = 0.1,
    schedule_type: str = "constant",
    num_total_steps: int = 1000,
) -> torch.Tensor:
    """
    Add diffusion noise to image tensor following VCD paper (Equation 2).

    This function implements the forward diffusion process where the original
    image v_0 is corrupted by adding Gaussian noise over T steps. At step T,
    the image becomes nearly indistinguishable from pure Gaussian noise.

    Args:
        image_tensor: Original image tensor, shape (B, C, H, W) or (C, H, W)
        noise_step: Number of noise steps to apply (T in paper)
                   - 500: Default for MME, LLaVA-Bench (Appendix A)
                   - 999: Default for POPE (Appendix A)
        gamma: Noise level parameter (γ in Equation 2, default: 0.1)
        schedule_type: Noise schedule type ("constant", "linear", "cosine")
        num_total_steps: Total steps in the schedule (default: 1000)

    Returns:
        Distorted image tensor with the same shape as input

    Note:
        The diffusion process is defined as:
        q(v_t | v_0) = N(v_t; sqrt(α̅_t) * v_0, (1 - α̅_t) * I)
        where α̅_t = ∏_{s=1}^t (1 - γ_s)
    """
    # Handle single image (add batch dimension)
    squeeze_output = False
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
        squeeze_output = True

    device = image_tensor.device
    dtype = image_tensor.dtype

    # Get noise schedule
    alphas_cumprod = get_diffusion_noise_schedule(
        num_total_steps, gamma, schedule_type
    ).to(device=device, dtype=dtype)

    # Clamp noise_step to valid range
    noise_step = min(noise_step, num_total_steps - 1)

    # Get alpha_bar at the specified step
    alpha_bar = alphas_cumprod[noise_step]

    # Sample Gaussian noise
    noise = torch.randn_like(image_tensor)

    # Apply diffusion: v_t = sqrt(α̅_t) * v_0 + sqrt(1 - α̅_t) * ε
    sqrt_alpha_bar = torch.sqrt(alpha_bar)
    sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    noisy_image = sqrt_alpha_bar * image_tensor + sqrt_one_minus_alpha_bar * noise

    if squeeze_output:
        noisy_image = noisy_image.squeeze(0)

    return noisy_image


def add_gaussian_noise(
    image_tensor: torch.Tensor,
    noise_std: float = 1.0,
) -> torch.Tensor:
    """
    Add simple Gaussian noise to image tensor.

    This is a simplified alternative to diffusion noise, useful for
    quick experiments or when exact diffusion process is not needed.

    Args:
        image_tensor: Original image tensor
        noise_std: Standard deviation of the Gaussian noise

    Returns:
        Noisy image tensor
    """
    noise = torch.randn_like(image_tensor) * noise_std
    return image_tensor + noise


def create_distorted_image(
    image_tensor: torch.Tensor,
    noise_step: int = 500,
    gamma: float = 0.1,
    method: str = "diffusion",
) -> torch.Tensor:
    """
    Create distorted image for VCD contrastive decoding.

    This is the main entry point for generating the distorted visual input v'
    used in the VCD formula:
        p_vcd(y | v, v', x) = softmax[(1+α) * logit(y|v,x) - α * logit(y|v',x)]

    Args:
        image_tensor: Original image tensor v
        noise_step: Number of noise steps (default: 500)
                   Higher values = more noise = more distortion
        gamma: Noise level per step (default: 0.1)
        method: Noise method ("diffusion" or "gaussian")

    Returns:
        Distorted image tensor v'

    Example:
        >>> image_tensor = process_images([image], image_processor, model.config)[0]
        >>> distorted_image = create_distorted_image(image_tensor, noise_step=500)
    """
    if method == "diffusion":
        return add_diffusion_noise(image_tensor, noise_step, gamma)
    elif method == "gaussian":
        # For gaussian, noise_step controls the std
        noise_std = noise_step / 100.0
        return add_gaussian_noise(image_tensor, noise_std)
    else:
        raise ValueError(f"Unknown noise method: {method}")
