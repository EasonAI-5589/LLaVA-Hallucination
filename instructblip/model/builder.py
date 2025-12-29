"""
InstructBLIP model builder.
"""
import logging
import os

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

from instructblip.model.blip2_vicuna_instruct import Blip2VicunaInstruct


# Pretrained model URLs
PRETRAINED_MODEL_URLS = {
    "vicuna7b": "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/InstructBLIP/instruct_blip_vicuna7b_trimmed.pth",
    "vicuna13b": "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/InstructBLIP/instruct_blip_vicuna13b_trimmed.pth",
}

# LLM model paths (local or HuggingFace)
# Use local paths if available, otherwise fall back to HuggingFace
LOCAL_MODEL_PATH = "/share/project/guoyichen/models/instructblip-vicuna-7b"
LLM_MODEL_PATHS = {
    "vicuna7b": LOCAL_MODEL_PATH if os.path.exists(LOCAL_MODEL_PATH) else "lmsys/vicuna-7b-v1.1",
    "vicuna13b": "lmsys/vicuna-13b-v1.1",
}


def load_instructblip_model(
    model_type="vicuna7b",
    llm_model=None,
    device="cuda",
    load_8bit=False,
    load_4bit=False,
    precision="fp16",
    use_grad_checkpoint=False,
):
    """
    Load InstructBLIP model.

    Args:
        model_type: Model type, either "vicuna7b" or "vicuna13b"
        llm_model: Path to LLM model (optional, will use default if not specified)
        device: Device to load model on
        load_8bit: Whether to load model in 8-bit precision
        load_4bit: Whether to load model in 4-bit precision
        precision: Vision encoder precision ("fp16" or "fp32")
        use_grad_checkpoint: Whether to use gradient checkpointing

    Returns:
        model: InstructBLIP model
        vis_processor: Image processor
    """
    assert model_type in ["vicuna7b", "vicuna13b"], \
        f"Invalid model_type: {model_type}. Must be 'vicuna7b' or 'vicuna13b'"

    if llm_model is None:
        llm_model = LLM_MODEL_PATHS[model_type]

    logging.info(f"Loading InstructBLIP {model_type} with LLM: {llm_model}")

    # Load model
    model = Blip2VicunaInstruct(
        vit_model="eva_clip_g",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=use_grad_checkpoint,
        vit_precision=precision,
        freeze_vit=True,
        num_query_token=32,
        llm_model=llm_model,
        prompt="",
        max_txt_len=128,
        max_output_txt_len=256,
        qformer_text_input=True,
    )

    # Load pretrained weights
    pretrained_url = PRETRAINED_MODEL_URLS[model_type]
    logging.info(f"Loading pretrained weights from: {pretrained_url}")
    model.load_from_pretrained(pretrained_url)

    # Move to device
    if load_8bit or load_4bit:
        # For quantized models, keep on CPU until inference
        pass
    else:
        model = model.to(device)

    model.eval()

    # Create image processor
    vis_processor = create_vis_processor(image_size=224)

    return model, vis_processor


def create_vis_processor(image_size=224):
    """Create image processor for InstructBLIP."""
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)

    normalize = transforms.Normalize(mean, std)

    transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
        normalize,
    ])

    return transform


class InstructBLIPProcessor:
    """Processor for InstructBLIP model input."""

    def __init__(self, image_size=224):
        self.vis_processor = create_vis_processor(image_size)

    def __call__(self, image, prompt):
        """
        Process image and prompt for InstructBLIP.

        Args:
            image: PIL Image or path to image
            prompt: Text prompt

        Returns:
            samples: Dict containing processed inputs
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            raise ValueError("Image must be a PIL Image or path to image")

        image_tensor = self.vis_processor(image)

        samples = {
            "image": image_tensor.unsqueeze(0),
            "prompt": [prompt] if isinstance(prompt, str) else prompt,
        }

        return samples


def get_instructblip_processor(image_size=224):
    """Get InstructBLIP processor."""
    return InstructBLIPProcessor(image_size)
