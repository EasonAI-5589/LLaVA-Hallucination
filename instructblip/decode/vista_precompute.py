"""
VISTA Visual Steering Vector Precomputation for InstructBLIP

This module enables offline precomputation of Visual Steering Vectors (VSV),
which significantly speeds up VISTA inference by avoiding per-sample VSV computation.

Key Insight from VISTA paper:
- VSV represents the "visual direction" in activation space
- This direction is generalizable across samples (similar to ICV)
- Pre-computing on demo samples provides equivalent hallucination reduction

Usage:
    # Step 1: Pre-compute VSV from demo samples (one-time)
    python -m instructblip.decode.vista_precompute \
        --model-type vicuna7b \
        --demo-image-folder /path/to/demo/images \
        --output-file vsv_instructblip_vicuna7b.pt

    # Step 2: Use pre-computed VSV in evaluation (fast!)
    python -m instructblip.evaluate.model_vqa_pope \
        --decode vista \
        --vsv --vsv-precomputed vsv_instructblip_vicuna7b.pt \
        ...

Reference: https://github.com/LzVv123456/VISTA
"""

import os
import json
import argparse
from typing import Optional, Tuple
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm
from PIL import Image

from .vista_steering import obtain_vsv, PCA


def precompute_vsv_from_demos(
    model,
    demo_samples: list,
    visual_token_num: int = 32,
    num_demos: int = 50,
    device: str = "cuda",
) -> Tuple[torch.Tensor, dict]:
    """
    Pre-compute Visual Steering Vector from demonstration samples.

    This follows the ICV/VISTA intuition that the "visual direction" can be
    extracted from a small set of demo samples and generalized to all inputs.

    Args:
        model: InstructBLIP model (Blip2VicunaInstruct)
        demo_samples: List of (image_tensor, prompt) tuples
        visual_token_num: Number of visual tokens (32 for InstructBLIP)
        num_demos: Number of demo samples to use
        device: Device to use

    Returns:
        vsv: Pre-computed visual steering vector (num_layers, hidden_dim)
        metadata: Dict with computation info
    """
    llm_model = model.llm_model

    # Collect hidden states from all demos
    all_pos_neg_pairs = []

    for idx, (image_tensor, prompt) in enumerate(tqdm(demo_samples[:num_demos], desc="Processing demos")):
        if image_tensor is None:
            continue

        # Move to device
        image = image_tensor.unsqueeze(0).to(device) if image_tensor.dim() == 3 else image_tensor.to(device)
        bs = image.size(0)

        # Encode image through Q-Former
        query_tokens = model.query_tokens.expand(bs, -1, -1)

        if model.qformer_text_input:
            text_Qformer = model.tokenizer(
                [prompt] if isinstance(prompt, str) else prompt,
                padding="longest",
                truncation=True,
                max_length=model.max_txt_len,
                return_tensors="pt",
            ).to(device)
            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(device)
            Qformer_atts = torch.cat([query_atts, text_Qformer.attention_mask], dim=1)

        with model.maybe_autocast():
            image_embeds = model.ln_vision(model.visual_encoder(image))
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(device)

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

        inputs_llm = model.llm_proj(query_output.last_hidden_state[:, :query_tokens.size(1), :])
        atts_llm = torch.ones(inputs_llm.size()[:-1], dtype=torch.long).to(device)

        llm_tokens = model.llm_tokenizer(
            [prompt] if isinstance(prompt, str) else prompt,
            padding="longest",
            return_tensors="pt"
        ).to(device)

        with model.maybe_autocast():
            inputs_embeds = llm_model.get_input_embeddings()(llm_tokens.input_ids)
            inputs_embeds = torch.cat([inputs_llm, inputs_embeds], dim=1)
            attention_mask = torch.cat([atts_llm, llm_tokens.attention_mask], dim=1)

        # Prepare pos/neg pairs (with/without visual tokens)
        # Ensure dtype matches model (half precision)
        neg_inputs_embeds = inputs_embeds[:, visual_token_num:, :].half()
        neg_attention_mask = attention_mask[:, visual_token_num:]

        pos_inputs_embeds = inputs_embeds.half()
        pos_attention_mask = attention_mask

        neg_kwargs = {
            "inputs_embeds": neg_inputs_embeds,
            "attention_mask": neg_attention_mask,
        }

        pos_kwargs = {
            "inputs_embeds": pos_inputs_embeds,
            "attention_mask": pos_attention_mask,
        }

        all_pos_neg_pairs.append([neg_kwargs, pos_kwargs])

    # Compute VSV from all collected pairs
    print(f"Computing VSV from {len(all_pos_neg_pairs)} demo samples...")
    visual_vector, neg_emb = obtain_vsv(llm_model, all_pos_neg_pairs, rank=1)

    metadata = {
        "num_demos": len(all_pos_neg_pairs),
        "visual_token_num": visual_token_num,
        "model_type": "instructblip",
        "vsv_shape": list(visual_vector.shape),
    }

    return visual_vector, metadata


def load_demo_images(image_folder: str, vis_processor, num_demos: int = 50) -> list:
    """
    Load demo images from a folder.

    Args:
        image_folder: Path to folder with demo images
        vis_processor: InstructBLIP visual processor
        num_demos: Number of images to load

    Returns:
        List of (image_tensor, generic_prompt) tuples
    """
    demos = []

    # Generic prompt for demo (asking about image content)
    generic_prompt = "Describe this image."

    # Get image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
    image_files = []

    for root, _, files in os.walk(image_folder):
        for f in files:
            if Path(f).suffix.lower() in image_extensions:
                image_files.append(os.path.join(root, f))

    # Sample images
    import random
    random.seed(42)  # Reproducible
    if len(image_files) > num_demos:
        image_files = random.sample(image_files, num_demos)

    # Load and process
    for img_path in tqdm(image_files, desc="Loading demo images"):
        try:
            image = Image.open(img_path).convert("RGB")
            image_tensor = vis_processor(image)
            demos.append((image_tensor, generic_prompt))
        except Exception as e:
            print(f"Failed to load {img_path}: {e}")
            continue

    return demos


def save_vsv(vsv: torch.Tensor, metadata: dict, output_file: str):
    """Save pre-computed VSV to file."""
    torch.save({
        "vsv": vsv.cpu(),
        "metadata": metadata,
    }, output_file)
    print(f"Saved VSV to {output_file}")
    print(f"  Shape: {vsv.shape}")
    print(f"  Metadata: {metadata}")


def load_vsv(vsv_file: str, device: str = "cuda") -> Tuple[torch.Tensor, dict]:
    """Load pre-computed VSV from file."""
    data = torch.load(vsv_file, map_location=device)
    return data["vsv"], data["metadata"]


def main():
    parser = argparse.ArgumentParser(description="Pre-compute VISTA VSV for InstructBLIP")
    parser.add_argument("--model-type", type=str, default="vicuna7b",
                        choices=["vicuna7b", "vicuna13b"])
    parser.add_argument("--demo-image-folder", type=str, required=True,
                        help="Folder with demo images for VSV computation")
    parser.add_argument("--output-file", type=str, required=True,
                        help="Output file for pre-computed VSV (.pt)")
    parser.add_argument("--num-demos", type=int, default=50,
                        help="Number of demo images to use")
    parser.add_argument("--precision", type=str, default="fp16",
                        choices=["fp16", "fp32"])

    args = parser.parse_args()

    # Load model
    from instructblip.model.builder import load_instructblip_model

    print(f"Loading InstructBLIP {args.model_type}...")
    model, vis_processor = load_instructblip_model(
        model_type=args.model_type,
        device="cuda",
        precision=args.precision,
    )
    model.eval()

    # Load demo images
    print(f"Loading demo images from {args.demo_image_folder}...")
    demos = load_demo_images(args.demo_image_folder, vis_processor, args.num_demos)
    print(f"Loaded {len(demos)} demo images")

    if len(demos) == 0:
        raise ValueError(f"No images found in {args.demo_image_folder}")

    # Pre-compute VSV
    with torch.no_grad():
        vsv, metadata = precompute_vsv_from_demos(
            model, demos,
            visual_token_num=32,
            num_demos=args.num_demos,
        )

    # Save
    save_vsv(vsv, metadata, args.output_file)


if __name__ == "__main__":
    main()
