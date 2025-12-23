"""
CHAIR Evaluation - Caption Generation Script for InstructBLIP

Generates image captions for COCO images to be evaluated with CHAIR metrics.

Usage:
    python -m instructblip.evaluate.model_chair \
        --model-type vicuna7b \
        --image-folder /path/to/COCO/val2014 \
        --answers-file ./results/chair_captions.jsonl
"""
import argparse
import torch
import os
import json
import re
import random
from tqdm import tqdm

from PIL import Image

from instructblip.model.builder import load_instructblip_model, create_vis_processor


def extract_image_id(image_file):
    """Extract image_id from filename (assuming COCO format: COCO_val2014_000000xxxxxx.jpg)"""
    if "COCO" in image_file:
        return int(image_file.split("_")[-1].split(".")[0])
    else:
        numbers = re.findall(r"\d+", image_file)
        return int(numbers[-1]) if numbers else 0


def eval_model(args):
    """Run CHAIR evaluation on InstructBLIP model."""
    # Load model
    print(f"Loading InstructBLIP {args.model_type}...")
    model, vis_processor = load_instructblip_model(
        model_type=args.model_type,
        llm_model=args.llm_model,
        device="cuda" if torch.cuda.is_available() else "cpu",
        precision=args.precision,
    )

    # Get all images from the folder
    image_files = [f for f in os.listdir(args.image_folder)
                   if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    # Sort for reproducibility
    image_files.sort()

    # Limit to subset_size if specified
    if args.subset_size > 0 and args.subset_size < len(image_files):
        random.seed(args.seed)
        image_files = random.sample(image_files, args.subset_size)
        image_files.sort()
        print(f"[INFO] Sampled {args.subset_size} images with seed {args.seed}")

    # Split into chunks for parallel processing
    if args.num_chunks > 1:
        chunk_size = len(image_files) // args.num_chunks
        start_idx = args.chunk_idx * chunk_size
        end_idx = start_idx + chunk_size if args.chunk_idx < args.num_chunks - 1 else len(image_files)
        image_files = image_files[start_idx:end_idx]
        print(f"[INFO] Processing chunk {args.chunk_idx}/{args.num_chunks}: images {start_idx}-{end_idx}")

    # Output file
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    # Caption generation prompt
    caption_prompt = "Please provide a detailed description of this image."

    print(f"[INFO] Generating captions for {len(image_files)} images...")

    for idx, image_file in enumerate(tqdm(image_files)):
        try:
            # Load and process image
            image_path = os.path.join(args.image_folder, image_file)
            image = Image.open(image_path).convert("RGB")
            image_tensor = vis_processor(image).unsqueeze(0).to(model.device)

            # Create samples dict for InstructBLIP
            samples = {
                "image": image_tensor,
                "prompt": [caption_prompt],
            }

            # Generate caption
            with torch.no_grad():
                outputs = model.generate(
                    samples,
                    use_nucleus_sampling=args.use_nucleus_sampling,
                    num_beams=args.num_beams,
                    max_length=args.max_new_tokens,
                    min_length=args.min_new_tokens,
                    top_p=args.top_p,
                    temperature=args.temperature,
                    repetition_penalty=args.repetition_penalty,
                )

            # Get the generated caption
            caption = outputs[0].strip()

            # Extract image_id for CHAIR evaluation
            image_id = extract_image_id(image_file)

            # Write result
            result = {
                "image_id": image_id,
                "caption": caption,
                "image_file": image_file,
                "model_id": f"instructblip-{args.model_type}",
            }
            ans_file.write(json.dumps(result) + "\n")
            ans_file.flush()

        except Exception as e:
            print(f"[ERROR] Failed to process {image_file}: {e}")
            continue

    ans_file.close()
    print(f"[INFO] Saved captions to {answers_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", type=str, default="vicuna7b",
                        choices=["vicuna7b", "vicuna13b"])
    parser.add_argument("--llm-model", type=str, default=None,
                        help="Path to LLM model (optional)")
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--precision", type=str, default="fp16",
                        choices=["fp16", "fp32"])

    # Sampling parameters
    parser.add_argument("--subset-size", type=int, default=500,
                        help="Number of images to sample. Set to 0 for all images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)

    # Generation parameters
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--min-new-tokens", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.5)
    parser.add_argument("--use-nucleus-sampling", action="store_true")

    args = parser.parse_args()
    eval_model(args)


if __name__ == "__main__":
    main()
