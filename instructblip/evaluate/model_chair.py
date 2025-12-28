"""
CHAIR Evaluation - Caption Generation Script for InstructBLIP

Generates image captions for COCO images to be evaluated with CHAIR metrics.

Supports:
- Greedy/Beam search (baseline)
- PAI (ECCV 2024)
- VISTA (ICML 2025) - vsv_lambda=0.17 for CHAIR
- VCD (CVPR 2024)
- DAMO (ICLR 2025)

Usage:
    # Greedy baseline
    python -m instructblip.evaluate.model_chair \
        --model-type vicuna7b \
        --image-folder /path/to/COCO/val2014 \
        --answers-file ./results/chair_captions.jsonl

    # VISTA (recommended vsv_lambda=0.17 for CHAIR)
    python -m instructblip.evaluate.model_chair \
        --model-type vicuna7b \
        --decode vista \
        --vsv --vsv-lambda 0.17 \
        --sla --sla-alpha 0.3 \
        --image-folder /path/to/COCO/val2014 \
        --answers-file ./results/chair_vista.jsonl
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

    # Setup decode method
    decode_method = args.decode.lower() if args.decode else "greedy"
    print(f"[INFO] Using decode method: {decode_method}")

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

            # Generate caption based on decode method
            with torch.no_grad():
                if decode_method == "greedy":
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
                    caption = outputs[0].strip()

                elif decode_method == "pai":
                    outputs = generate_with_pai(model, samples, args)
                    caption = outputs[0].strip()

                elif decode_method == "vista":
                    outputs = generate_with_vista(model, samples, args)
                    caption = outputs[0].strip()

                elif decode_method == "vcd":
                    outputs = generate_with_vcd(model, samples, args)
                    caption = outputs[0].strip()

                elif decode_method == "damo":
                    outputs = generate_with_damo(model, samples, args)
                    caption = outputs[0].strip()

                else:
                    raise ValueError(f"Unknown decode method: {decode_method}")

            # Extract image_id for CHAIR evaluation
            image_id = extract_image_id(image_file)

            # Write result
            result = {
                "image_id": image_id,
                "caption": caption,
                "image_file": image_file,
                "model_id": f"instructblip-{args.model_type}-{decode_method}",
            }
            ans_file.write(json.dumps(result) + "\n")
            ans_file.flush()

        except Exception as e:
            print(f"[ERROR] Failed to process {image_file}: {e}")
            continue

    ans_file.close()
    print(f"[INFO] Saved captions to {answers_file}")


def generate_with_pai(model, samples, args):
    """Generate with PAI decode method."""
    from instructblip.decode import PAIConfig, apply_pai_decode_instructblip, reset_pai_decode_instructblip

    # Build PAI config
    pai_config = PAIConfig(
        use_attn=True,
        alpha=args.pai_alpha,
        use_cfg=args.pai_cfg,
        gamma=args.pai_gamma,
        start_layer=2,
        end_layer=32,
    )

    image = samples["image"]
    prompt = samples["prompt"]
    bs = image.size(0)

    # Encode image through Q-Former
    query_tokens = model.query_tokens.expand(bs, -1, -1)

    if model.qformer_text_input:
        text_Qformer = model.tokenizer(
            prompt if isinstance(prompt, list) else [prompt] * bs,
            padding="longest",
            truncation=True,
            max_length=model.max_txt_len,
            return_tensors="pt",
        ).to(image.device)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(image.device)
        Qformer_atts = torch.cat([query_atts, text_Qformer.attention_mask], dim=1)

    with model.maybe_autocast():
        image_embeds = model.ln_vision(model.visual_encoder(image))
    image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)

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
    atts_llm = torch.ones(inputs_llm.size()[:-1], dtype=torch.long).to(image.device)

    llm_tokens = model.llm_tokenizer(
        prompt if isinstance(prompt, list) else [prompt] * bs,
        padding="longest",
        return_tensors="pt"
    ).to(image.device)

    with model.maybe_autocast():
        inputs_embeds = model.llm_model.get_input_embeddings()(llm_tokens.input_ids)
        inputs_embeds = torch.cat([inputs_llm, inputs_embeds], dim=1)
        attention_mask = torch.cat([atts_llm, llm_tokens.attention_mask], dim=1)

        # Apply PAI
        logits_processor = apply_pai_decode_instructblip(
            model, inputs_embeds, attention_mask,
            visual_token_num=32, pai_config=pai_config
        )

        # Generate
        outputs = model.llm_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            do_sample=args.use_nucleus_sampling,
            top_p=args.top_p,
            temperature=args.temperature,
            num_beams=args.num_beams,
            max_length=args.max_new_tokens,
            min_length=args.min_new_tokens,
            repetition_penalty=args.repetition_penalty,
            logits_processor=logits_processor if logits_processor else None,
        )

        # Reset PAI
        reset_pai_decode_instructblip(model, pai_config)

    outputs[outputs == 0] = 2
    output_text = model.llm_tokenizer.batch_decode(outputs, skip_special_tokens=True)
    output_text = [text.strip() for text in output_text]

    return output_text


def generate_with_vista(model, samples, args):
    """
    Generate with VISTA decode method.

    VISTA (ICML 2025) - Visual Self-verification Augmentation
    - VSV: Visual Steering Vector (vsv_lambda=0.17 for CHAIR per paper)
    - SLA: Self-Logits Augmentation
    """
    from instructblip.decode import VISTAConfig, apply_vista_decode_instructblip

    # Build VISTA config
    vista_config = VISTAConfig(
        use_vsv=args.vsv,
        vsv_lambda=args.vsv_lambda,
        vsv_layers=args.vsv_layers,
        vsv_precomputed=args.vsv_precomputed,
        use_sla=args.sla,
        sla_layers=args.sla_layers,
        sla_alpha=args.sla_alpha,
    )

    image = samples["image"]
    prompt = samples["prompt"]
    bs = image.size(0)

    # Encode image through Q-Former
    query_tokens = model.query_tokens.expand(bs, -1, -1)

    if model.qformer_text_input:
        text_Qformer = model.tokenizer(
            prompt if isinstance(prompt, list) else [prompt] * bs,
            padding="longest",
            truncation=True,
            max_length=model.max_txt_len,
            return_tensors="pt",
        ).to(image.device)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(image.device)
        Qformer_atts = torch.cat([query_atts, text_Qformer.attention_mask], dim=1)

    with model.maybe_autocast():
        image_embeds = model.ln_vision(model.visual_encoder(image))
    image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)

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
    atts_llm = torch.ones(inputs_llm.size()[:-1], dtype=torch.long).to(image.device)

    llm_tokens = model.llm_tokenizer(
        prompt if isinstance(prompt, list) else [prompt] * bs,
        padding="longest",
        return_tensors="pt"
    ).to(image.device)

    with model.maybe_autocast():
        inputs_embeds = model.llm_model.get_input_embeddings()(llm_tokens.input_ids)
        inputs_embeds = torch.cat([inputs_llm, inputs_embeds], dim=1)
        attention_mask = torch.cat([atts_llm, llm_tokens.attention_mask], dim=1)

        # Apply VISTA
        cleanup_fn = apply_vista_decode_instructblip(
            model, inputs_embeds, attention_mask,
            visual_token_num=32, vista_config=vista_config
        )

        # Generate
        outputs = model.llm_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            do_sample=args.use_nucleus_sampling,
            top_p=args.top_p,
            temperature=args.temperature,
            num_beams=args.num_beams,
            max_length=args.max_new_tokens,
            min_length=args.min_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )

        # Cleanup VISTA
        cleanup_fn()

    outputs[outputs == 0] = 2
    output_text = model.llm_tokenizer.batch_decode(outputs, skip_special_tokens=True)
    output_text = [text.strip() for text in output_text]

    return output_text


def generate_with_vcd(model, samples, args):
    """Generate with VCD decode method."""
    from instructblip.decode import VCDConfig, apply_vcd_decode_instructblip

    # Build VCD config
    vcd_config = VCDConfig(
        cd_alpha=args.vcd_alpha,
        cd_beta=args.vcd_beta,
        noise_step=args.vcd_noise_step,
        gamma=0.1,
        noise_method="diffusion",
    )

    image = samples["image"]
    prompt = samples["prompt"][0] if isinstance(samples["prompt"], list) else samples["prompt"]

    # Apply VCD
    original_inputs_embeds, original_attention_mask, logits_processor = apply_vcd_decode_instructblip(
        model, image, prompt, vcd_config
    )

    with model.maybe_autocast():
        outputs = model.llm_model.generate(
            inputs_embeds=original_inputs_embeds,
            attention_mask=original_attention_mask,
            do_sample=args.use_nucleus_sampling,
            top_p=args.top_p,
            temperature=args.temperature,
            num_beams=args.num_beams,
            max_length=args.max_new_tokens,
            min_length=args.min_new_tokens,
            repetition_penalty=args.repetition_penalty,
            logits_processor=logits_processor,
        )

    outputs[outputs == 0] = 2
    output_text = model.llm_tokenizer.batch_decode(outputs, skip_special_tokens=True)
    output_text = [text.strip() for text in output_text]

    return output_text


def generate_with_damo(model, samples, args):
    """
    Generate with DAMO decode method.

    DAMO (ICLR 2025) - Decoding by Accumulating Activations Momentum
    """
    from instructblip.decode import DAMOConfig, apply_damo_decode_instructblip

    # Build DAMO config
    damo_config = DAMOConfig(
        alpha=args.damo_alpha,
        beta1=args.damo_beta1,
        beta2=args.damo_beta2,
        tau=args.damo_tau,
        start_layer=args.damo_start_layer,
    )

    # Apply DAMO hooks
    cleanup_fn = apply_damo_decode_instructblip(model, damo_config)

    try:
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
    finally:
        cleanup_fn()

    return outputs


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

    # Decode method
    parser.add_argument("--decode", type=str, default="greedy",
                        choices=["greedy", "pai", "vista", "vcd", "damo"],
                        help="Decoding method to use")

    # PAI parameters
    parser.add_argument("--pai-alpha", type=float, default=0.2,
                        help="PAI attention amplification")
    parser.add_argument("--pai-gamma", type=float, default=1.1,
                        help="PAI CFG guidance scale")
    parser.add_argument("--pai-cfg", action="store_true", default=True,
                        help="Enable PAI CFG")

    # VISTA parameters
    parser.add_argument("--vsv", action="store_true",
                        help="Enable VSV (Visual Steering Vector)")
    parser.add_argument("--vsv-lambda", type=float, default=0.17,
                        help="VSV lambda (0.17 for CHAIR per paper, 0.01 for POPE)")
    parser.add_argument("--vsv-layers", type=str, default=None,
                        help="VSV target layers")
    parser.add_argument("--vsv-precomputed", type=str, default=None,
                        help="Path to pre-computed VSV file (.pt)")
    parser.add_argument("--sla", action="store_true",
                        help="Enable SLA (Self-Logits Augmentation)")
    parser.add_argument("--sla-layers", type=str, default="25,30",
                        help="SLA early layers")
    parser.add_argument("--sla-alpha", type=float, default=0.3,
                        help="SLA mixing weight")

    # VCD parameters
    parser.add_argument("--vcd-alpha", type=float, default=1.0,
                        help="VCD contrastive weight")
    parser.add_argument("--vcd-beta", type=float, default=0.1,
                        help="VCD plausibility threshold")
    parser.add_argument("--vcd-noise-step", type=int, default=500,
                        help="VCD noise steps (500 for CHAIR)")

    # DAMO parameters
    parser.add_argument("--damo-alpha", type=float, default=0.7,
                        help="DAMO momentum decay")
    parser.add_argument("--damo-beta1", type=float, default=0.20,
                        help="DAMO normal momentum weight")
    parser.add_argument("--damo-beta2", type=float, default=0.40,
                        help="DAMO hallucination-triggered weight")
    parser.add_argument("--damo-tau", type=float, default=-0.30,
                        help="DAMO cosine similarity threshold")
    parser.add_argument("--damo-start-layer", type=int, default=16,
                        help="DAMO start layer for monitoring")

    args = parser.parse_args()
    eval_model(args)


if __name__ == "__main__":
    main()
