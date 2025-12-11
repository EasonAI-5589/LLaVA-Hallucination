"""
VISTA Decode Utilities
"""

from dataclasses import dataclass
from typing import Optional, Callable
import torch

from .vista_steering import obtain_vsv, add_logits_flag, remove_logits_flag
from .vista_layers import add_vsv_layers, remove_vsv_layers, get_lm_pipeline


@dataclass
class VISTAConfig:
    """Configuration for VISTA decoding."""

    # VSV (Visual Steering Vector) parameters
    use_vsv: bool = False
    vsv_lambda: float = 0.1
    vsv_layers: Optional[str] = None  # e.g., "2,32" or None for all layers

    # SLA (Self-Logits Augmentation) parameters
    use_sla: bool = False
    sla_layers: str = "25,30"  # Early layers for logits computation
    sla_alpha: float = 0.3     # Mix weight for early layer logits


def prepare_neg_prompt_kwargs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    image_token_id: int,
):
    """
    Prepare negative prompt (without image) for VSV computation.
    Removes the image token from input_ids.
    """
    # Find image token position
    img_positions = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]

    if len(img_positions) == 0:
        # No image token, return original
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    img_idx = img_positions[0].item()

    # Remove image token
    neg_input_ids = torch.cat([
        input_ids[:, :img_idx],
        input_ids[:, img_idx + 1:]
    ], dim=1)

    neg_attention_mask = torch.cat([
        attention_mask[:, :img_idx],
        attention_mask[:, img_idx + 1:]
    ], dim=1)

    return {
        "input_ids": neg_input_ids,
        "attention_mask": neg_attention_mask,
    }


def apply_vista_decode(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    past_key_values,
    inputs_embeds: torch.Tensor,
    vista_config: VISTAConfig,
    image_token_id: int,
    visual_token_num: int,
) -> Callable:
    """
    Apply VISTA decoding method.

    Args:
        model: The language model
        input_ids: Input token IDs
        attention_mask: Attention mask
        position_ids: Position IDs
        past_key_values: Past key values
        inputs_embeds: Input embeddings (with image features)
        vista_config: VISTA configuration
        image_token_id: Token ID for image placeholder
        visual_token_num: Number of visual tokens

    Returns:
        cleanup_fn: Function to call after generation to cleanup VSV layers
    """

    # Find image token position for neg prompt
    img_positions = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]

    if len(img_positions) == 0:
        # No image token, skip VISTA
        def noop():
            pass
        return noop

    img_start_idx = img_positions[0].item()

    # Apply VSV
    if vista_config.use_vsv:
        # Prepare negative prompt (without image embeddings)
        # Remove visual tokens from inputs_embeds
        neg_inputs_embeds = torch.cat([
            inputs_embeds[:, :img_start_idx, :],
            inputs_embeds[:, img_start_idx + visual_token_num:, :]
        ], dim=1)

        neg_attention_mask = torch.cat([
            attention_mask[:, :img_start_idx],
            attention_mask[:, img_start_idx + visual_token_num:]
        ], dim=1)

        neg_kwargs = {
            "inputs_embeds": neg_inputs_embeds,
            "attention_mask": neg_attention_mask,
        }

        pos_kwargs = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
        }

        # Compute VSV
        visual_vector, _ = obtain_vsv(model, [[neg_kwargs, pos_kwargs]])

        # Add VSV layers
        add_vsv_layers(
            model,
            torch.stack([visual_vector], dim=1).to(inputs_embeds.device),
            [vista_config.vsv_lambda],
            tar_layers=vista_config.vsv_layers
        )

    # Apply SLA flags
    if vista_config.use_sla:
        add_logits_flag(
            model,
            logits_aug=True,
            logits_layers=vista_config.sla_layers,
            logits_alpha=vista_config.sla_alpha
        )

    def cleanup():
        """Cleanup function to remove VSV layers and SLA flags."""
        if vista_config.use_vsv:
            remove_vsv_layers(model)
        if vista_config.use_sla:
            remove_logits_flag(model)

    return cleanup


def compute_sla_logits(
    model,
    hidden_states_dict: dict,
    sla_layers: str,
    sla_alpha: float,
    final_logits: torch.Tensor,
) -> torch.Tensor:
    """
    Compute Self-Logits Augmentation.
    Mix early layer logits with final layer logits.

    Args:
        model: The language model
        hidden_states_dict: Dictionary of hidden states from each layer
        sla_layers: Comma-separated layer indices, e.g., "25,30"
        sla_alpha: Mix weight for early layer logits
        final_logits: Final layer logits

    Returns:
        Mixed logits
    """
    lm_pipeline = get_lm_pipeline(model)

    layer_indices = [int(x) for x in sla_layers.split(",")]

    early_logits_list = []
    for layer_idx in layer_indices:
        if layer_idx in hidden_states_dict:
            hidden = hidden_states_dict[layer_idx]
            # Apply LM head to early layer hidden states
            early_logits = lm_pipeline(hidden)
            early_logits_list.append(early_logits)

    if not early_logits_list:
        return final_logits

    # Average early layer logits
    early_logits = torch.stack(early_logits_list).mean(dim=0)

    # Mix with final logits
    mixed_logits = (1 - sla_alpha) * final_logits + sla_alpha * early_logits

    return mixed_logits
