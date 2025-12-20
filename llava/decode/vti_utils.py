"""
VTI Decode Utilities
"""

from dataclasses import dataclass
from typing import Optional, Callable
import torch
import json
import os
from PIL import Image

# Get the directory where this module is located
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VTI_DEMO_FILE = os.path.join(_MODULE_DIR, "vti_demos.jsonl")

from .vti_steering import (
    obtain_visual_vti, obtain_textual_vti,
    create_corrupted_image
)
from .vti_layers import add_vti_layers, remove_vti_layers


@dataclass
class VTIConfig:
    """Configuration for VTI decoding."""

    # Visual VTI parameters
    use_visual: bool = True
    alpha_visual: float = 0.9      # Vision direction injection strength

    # Textual VTI parameters
    use_textual: bool = True
    alpha_textual: float = 0.9     # Text direction injection strength

    # Pre-computation parameters
    num_demos: int = 50            # Number of demos for direction computation
    num_trials: int = 50           # Number of corrupted versions per image
    mask_ratio: float = 0.99       # Image patch mask ratio

    # Pre-computed direction file paths (if already computed)
    visual_direction_path: Optional[str] = None
    textual_direction_path: Optional[str] = None


def load_vti_demos(demo_file: str, num_demos: int = 50):
    """
    Load VTI demo data from JSONL file.

    Expected format per line:
    {
        "image": "COCO_train2014_xxx.jpg",
        "question": "Describe this image...",
        "value": "Correct description...",
        "h_value": "Hallucinated description..."
    }
    """
    demos = []
    with open(demo_file, 'r') as f:
        for line in f:
            demos.append(json.loads(line.strip()))
    return demos[:num_demos]


def process_image(image_processor, image_raw):
    """Process raw image using the image processor."""
    import numpy as np

    answer = image_processor(image_raw)

    if 'pixel_values' in answer:
        answer = answer['pixel_values'][0]

    if isinstance(answer, np.ndarray):
        answer = torch.from_numpy(answer)
    elif isinstance(answer, torch.Tensor):
        return answer
    else:
        raise ValueError("Unexpected output format from image_processor.")

    return answer


def get_vti_prompts(model, tokenizer, data_demos, question, conv_mode="vicuna_v1"):
    """
    Prepare positive and negative text inputs for Textual VTI.

    Returns:
        List of (neg_input_ids, pos_input_ids) tuples
    """
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token

    qs = question
    if hasattr(model.config, 'mm_use_im_start_end') and model.config.mm_use_im_start_end:
        from llava.constants import DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
    else:
        qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)

    prompts_positive = [conv.get_prompt() + k['value'] for k in data_demos]
    prompts_negative = [conv.get_prompt() + k['h_value'] for k in data_demos]

    input_ids_positive = [
        tokenizer_image_token(p, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        for p in prompts_positive
    ]
    input_ids_negative = [
        tokenizer_image_token(p, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        for p in prompts_negative
    ]

    inputs = [
        (input_ids_negative[i], input_ids_positive[i])
        for i in range(len(input_ids_negative))
    ]

    return inputs


def compute_vti_directions(
    model,
    tokenizer,
    image_processor,
    demo_file: str,
    data_dir: str,
    vti_config: VTIConfig,
    conv_mode: str = "vicuna_v1",
    patch_size: int = 14,
):
    """
    Pre-compute VTI direction vectors (offline).

    Args:
        model: The VLM model
        tokenizer: The tokenizer
        image_processor: The image processor
        demo_file: Path to demo JSONL file
        data_dir: Path to COCO data directory
        vti_config: VTI configuration
        conv_mode: Conversation template mode
        patch_size: ViT patch size

    Returns:
        visual_direction: Vision Encoder direction
        textual_direction: LLM Decoder direction
    """
    # Check for pre-computed directions
    if vti_config.visual_direction_path and os.path.exists(vti_config.visual_direction_path):
        visual_direction = torch.load(vti_config.visual_direction_path)
    else:
        visual_direction = None

    if vti_config.textual_direction_path and os.path.exists(vti_config.textual_direction_path):
        textual_direction = torch.load(vti_config.textual_direction_path)
    else:
        textual_direction = None

    # If both are loaded, return early
    if visual_direction is not None and textual_direction is not None:
        return visual_direction, textual_direction

    # Load demos
    demos = load_vti_demos(demo_file, vti_config.num_demos)

    # Prepare image data
    image_tensors = []  # [(corrupted_list, original), ...]

    for demo in demos:
        image_path = os.path.join(data_dir, 'train2014', demo['image'])
        if not os.path.exists(image_path):
            # Try without train2014 subdirectory
            image_path = os.path.join(data_dir, demo['image'])

        image_raw = Image.open(image_path).convert("RGB")
        image_tensor = process_image(image_processor, image_raw)

        # Create corrupted versions
        corrupted_list = create_corrupted_image(
            image_tensor,
            mask_ratio=vti_config.mask_ratio,
            patch_size=patch_size,
            num_trials=vti_config.num_trials
        )
        image_tensors.append((corrupted_list, image_tensor))

    # Compute Visual VTI
    if vti_config.use_visual and visual_direction is None:
        print("Computing Visual VTI direction...")
        visual_direction, _ = obtain_visual_vti(model, image_tensors, rank=1)
        print(f"Visual VTI direction shape: {visual_direction.shape}")

    # Prepare text inputs for Textual VTI
    if vti_config.use_textual and textual_direction is None:
        question = demos[0].get('question', "Describe this image in detail.")
        inputs = get_vti_prompts(model, tokenizer, demos, question, conv_mode)

        print("Computing Textual VTI direction...")
        textual_direction, _ = obtain_textual_vti(model, inputs, image_tensors, rank=1)
        print(f"Textual VTI direction shape: {textual_direction.shape}")

    return visual_direction, textual_direction


def apply_vti_decode(
    model,
    visual_direction: Optional[torch.Tensor],
    textual_direction: Optional[torch.Tensor],
    vti_config: VTIConfig,
) -> Callable:
    """
    Apply VTI decoding by injecting pre-computed directions.

    Args:
        model: The VLM model
        visual_direction: Pre-computed visual direction
        textual_direction: Pre-computed textual direction
        vti_config: VTI configuration

    Returns:
        cleanup_fn: Function to call after inference to remove VTI layers
    """
    visual_injected = False
    textual_injected = False

    # Inject Visual VTI
    if vti_config.use_visual and visual_direction is not None:
        try:
            vision_model = model.model.vision_tower.vision_tower.vision_model
            # Skip CLS token (index 0)
            visual_dir = visual_direction[1:] if visual_direction.shape[0] > 1 else visual_direction
            add_vti_layers(
                vision_model,
                torch.stack([visual_dir], dim=1).cuda(),
                alpha=[vti_config.alpha_visual]
            )
            visual_injected = True
            print(f"Visual VTI injected with alpha={vti_config.alpha_visual}")
        except Exception as e:
            print(f"Warning: Failed to inject Visual VTI: {e}")

    # Inject Textual VTI
    if vti_config.use_textual and textual_direction is not None:
        try:
            # Skip first layer (index 0)
            textual_dir = textual_direction[1:] if textual_direction.shape[0] > 1 else textual_direction
            add_vti_layers(
                model,
                torch.stack([textual_dir], dim=1).cuda(),
                alpha=[vti_config.alpha_textual]
            )
            textual_injected = True
            print(f"Textual VTI injected with alpha={vti_config.alpha_textual}")
        except Exception as e:
            print(f"Warning: Failed to inject Textual VTI: {e}")

    def cleanup():
        """Cleanup function to remove VTI layers."""
        if visual_injected:
            try:
                vision_model = model.model.vision_tower.vision_tower.vision_model
                remove_vti_layers(vision_model)
            except Exception as e:
                print(f"Warning: Failed to remove Visual VTI: {e}")

        if textual_injected:
            try:
                remove_vti_layers(model)
            except Exception as e:
                print(f"Warning: Failed to remove Textual VTI: {e}")

    return cleanup


def save_vti_directions(
    visual_direction: Optional[torch.Tensor],
    textual_direction: Optional[torch.Tensor],
    save_dir: str,
    prefix: str = "vti"
):
    """
    Save pre-computed VTI directions to files.

    Args:
        visual_direction: Visual direction tensor
        textual_direction: Textual direction tensor
        save_dir: Directory to save files
        prefix: Filename prefix
    """
    os.makedirs(save_dir, exist_ok=True)

    if visual_direction is not None:
        visual_path = os.path.join(save_dir, f"{prefix}_visual_direction.pt")
        torch.save(visual_direction, visual_path)
        print(f"Saved visual direction to {visual_path}")

    if textual_direction is not None:
        textual_path = os.path.join(save_dir, f"{prefix}_textual_direction.pt")
        torch.save(textual_direction, textual_path)
        print(f"Saved textual direction to {textual_path}")
