"""
mPLUG-Owl2 CHAIR Evaluation - Caption Generation Script

Generates image captions for COCO images to be evaluated with CHAIR metrics.
Supports decoding methods: greedy, PAI, VISTA, VTI, VCD.

Usage:
    python -m mplug_owl2.evaluate.model_chair \
        --model-path /path/to/mplug-owl2 \
        --image-folder /path/to/COCO/val2014 \
        --answers-file ./results/chair_captions.jsonl \
        --decode greedy
"""

import argparse
import torch
import os
import json
import re
import random
from tqdm import tqdm

from PIL import Image

from mplug_owl2.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from mplug_owl2.conversation import conv_templates
from mplug_owl2.model.builder import load_pretrained_model
from mplug_owl2.mm_utils import (
    process_images,
    tokenizer_image_token,
    get_model_name_from_path,
    KeywordsStoppingCriteria
)

# Import decode methods - use mPLUG-specific implementations where available
from mplug_owl2.decode import PAIConfig, apply_pai_decode
from mplug_owl2.decode import DAMOConfig, apply_damo_decode
from mplug_owl2.decode import VISTAConfig, obtain_vsv, add_vsv_layers, remove_vsv_layers, add_logits_flag, remove_logits_flag
from mplug_owl2.decode import VTIConfig, compute_vti_directions, apply_vti_decode
from mplug_owl2.decode import VCDConfig, prepare_vcd_inputs, vcd_generate


def extract_image_id(image_file):
    """Extract image_id from filename (assuming COCO format: COCO_val2014_000000xxxxxx.jpg)"""
    if 'COCO' in image_file:
        return int(image_file.split('_')[-1].split('.')[0])
    else:
        numbers = re.findall(r'\d+', image_file)
        return int(numbers[-1]) if numbers else 0


def load_image(image_file):
    """Load and preprocess image for mPLUG-Owl2"""
    image = Image.open(image_file).convert("RGB")
    max_edge = max(image.size)
    image = image.resize((max_edge, max_edge))
    return image


def eval_model(args):
    # Model
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)

    # DAMO uses hook-based momentum decoding (not model replacement)
    if args.decode == "damo":
        print(f"[DAMO] Using hook-based momentum decoding")

    print(f"[INFO] Loading model: {model_name}")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name,
    )
    tokenizer.padding_side = "left"
    if not hasattr(tokenizer, "pad_token_id") or tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Get all images from the folder
    image_files = [f for f in os.listdir(args.image_folder)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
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

    # PAI configuration
    pai_config = None
    if args.decode == 'pai':
        pai_config = PAIConfig(
            use_attn=args.pai_use_attn,
            alpha=args.pai_alpha,
            use_cfg=args.pai_use_cfg,
            gamma=args.pai_gamma,
        )
        print(f"[PAI] Config: alpha={pai_config.alpha}, cfg={pai_config.use_cfg}")

    # VISTA configuration
    vista_config = None
    if args.decode == 'vista':
        vista_config = VISTAConfig(
            use_vsv=args.vista_vsv,
            vsv_lambda=args.vista_vsv_lambda,
            use_sla=args.vista_sla,
            sla_layers=args.vista_sla_layers,
            sla_alpha=args.vista_sla_alpha,
        )
        print(f"[VISTA] Config: vsv={vista_config.use_vsv}, lambda={vista_config.vsv_lambda}")

    # VTI configuration
    vti_config = None
    vti_cleanup = None
    if args.decode == 'vti':
        vti_config = VTIConfig(
            use_visual=args.vti_visual,
            use_textual=args.vti_textual,
            alpha_visual=args.vti_alpha_visual,
            alpha_textual=args.vti_alpha_textual,
            num_demos=args.vti_num_demos,
        )
        print(f"[VTI] Computing directions...")
        visual_direction, textual_direction = compute_vti_directions(
            model, tokenizer, image_processor,
            demo_file=args.vti_demo_file,
            data_dir=args.vti_data_dir or os.path.dirname(args.image_folder.rstrip('/')),
            vti_config=vti_config,
            conv_mode=args.conv_mode,
            model_type="mplug_owl2",
        )
        vti_cleanup = apply_vti_decode(model, visual_direction, textual_direction, vti_config)
        print(f"[VTI] Directions injected")

    # DAMO: Use hook-based momentum decoding
    damo_cleanup = None
    if args.decode == 'damo':
        damo_config = DAMOConfig(
            alpha=args.damo_alpha,
            beta1=args.damo_beta1,
            beta2=args.damo_beta2,
            tau=args.damo_tau,
            start_layer=args.damo_start_layer,
        )
        damo_cleanup = apply_damo_decode(model, damo_config)
        print(f"[DAMO] Config: alpha={args.damo_alpha}, beta1={args.damo_beta1}, "
              f"beta2={args.damo_beta2}, tau={args.damo_tau}, start_layer={args.damo_start_layer}")

    # VCD configuration (CVPR 2024 Highlight)
    vcd_config = None
    if args.decode == 'vcd':
        vcd_config = VCDConfig(
            cd_alpha=args.vcd_alpha,
            cd_beta=args.vcd_beta,
            noise_step=args.vcd_noise_step,
            gamma=args.vcd_gamma,
        )
        print(f"[VCD] Config: alpha={vcd_config.cd_alpha}, beta={vcd_config.cd_beta}, "
              f"noise_step={vcd_config.noise_step}, gamma={vcd_config.gamma}")

    # Generate captions
    for image_file in tqdm(image_files, desc="Generating captions"):
        image_id = extract_image_id(image_file)
        image_path = os.path.join(args.image_folder, image_file)

        try:
            image = load_image(image_path)
        except Exception as e:
            print(f"[WARN] Failed to load {image_file}: {e}")
            continue

        image_tensor = process_images([image], image_processor).to(model.device, dtype=torch.float16)

        # Prepare prompt
        prompt_text = f"{DEFAULT_IMAGE_TOKEN}{args.question.strip()}"
        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], prompt_text)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids = input_ids.unsqueeze(0).to(model.device)

        pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        attention_mask = torch.ones_like(input_ids)
        stopping_criteria = KeywordsStoppingCriteria([conv.sep2], tokenizer, input_ids)

        # Apply PAI
        logits_processor = None
        if pai_config is not None:
            logits_processor = apply_pai_decode(
                model, input_ids, args.visual_token_num, pai_config
            )

        # Apply VISTA VSV
        vista_cleanup = None
        if vista_config is not None and vista_config.use_vsv:
            img_positions = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
            if len(img_positions) > 0:
                img_idx = img_positions[0].item()
                neg_input_ids = torch.cat([
                    input_ids[:, :img_idx],
                    input_ids[:, img_idx + 1:]
                ], dim=1)
                neg_kwargs = {"input_ids": neg_input_ids, "images": None}
                pos_kwargs = {"input_ids": input_ids, "images": image_tensor}
                visual_vector, _ = obtain_vsv(model, [[neg_kwargs, pos_kwargs]])
                add_vsv_layers(
                    model,
                    visual_vector,  # shape: [num_layers, hidden_dim]
                    vista_config.vsv_lambda,
                    tar_layers=vista_config.vsv_layers
                )
                vista_cleanup = True

        # Apply VISTA SLA
        if vista_config is not None and vista_config.use_sla:
            add_logits_flag(model, True, vista_config.sla_layers, vista_config.sla_alpha)

        with torch.inference_mode():
            # VCD uses custom generation loop
            if vcd_config is not None:
                images_cd = prepare_vcd_inputs(image_tensor, vcd_config)
                output_ids = vcd_generate(
                    model,
                    input_ids=input_ids,
                    images=image_tensor,
                    images_cd=images_cd,
                    vcd_config=vcd_config,
                    attention_mask=attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature if args.temperature > 0 else 1.0,
                    top_p=args.top_p,
                    do_sample=args.temperature > 0,
                    stopping_criteria=[stopping_criteria],
                    pad_token_id=pad_token_id,
                )
            else:
                # VISTA (ICML 2025) official settings from chair_eval.py:
                # - do_sample=False (greedy), temperature=1.0, num_beams=1
                # - output_hidden_states=True (for SLA), repetition_penalty=1.0
                # - no_repeat_ngram_size=3 to prevent sentence-level repetition
                if vista_config is not None:
                    generate_kwargs = {
                        'do_sample': False,
                        'temperature': 1.0,
                        'num_beams': args.num_beams,
                        'max_new_tokens': args.max_new_tokens,
                        'use_cache': True,
                        'output_hidden_states': vista_config.use_sla,
                        'repetition_penalty': getattr(args, 'repetition_penalty', 1.0),
                        'no_repeat_ngram_size': 3,
                        'stopping_criteria': [stopping_criteria],
                        'pad_token_id': pad_token_id,
                    }
                else:
                    temperature = args.temperature
                    do_sample = True if args.temperature > 0 else False
                    generate_kwargs = {
                        'do_sample': do_sample,
                        'temperature': temperature if temperature > 0 else None,
                        'top_p': args.top_p,
                        'num_beams': args.num_beams,
                        'max_new_tokens': args.max_new_tokens,
                        'use_cache': True,
                        'stopping_criteria': [stopping_criteria],
                        'pad_token_id': pad_token_id,
                    }
                if logits_processor is not None:
                    generate_kwargs['logits_processor'] = logits_processor

                output_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    images=image_tensor,
                    **generate_kwargs
                )

        # Cleanup VISTA
        if vista_cleanup:
            remove_vsv_layers(model)
        if vista_config is not None and vista_config.use_sla:
            remove_logits_flag(model)

        outputs = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()

        # Write in CHAIR format: {"image_id": int, "caption": str}
        ans_file.write(json.dumps({"image_id": image_id, "caption": outputs}) + "\n")
        ans_file.flush()

    ans_file.close()

    # Cleanup VTI
    if vti_cleanup is not None:
        vti_cleanup()

    # Cleanup DAMO
    if damo_cleanup is not None:
        damo_cleanup()
        print("[DAMO] DAMO hooks removed from model")

    print(f"[INFO] Captions saved to {answers_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Model arguments
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--conv-mode", type=str, default="mplug_owl2")

    # Data arguments
    parser.add_argument("--image-folder", type=str, required=True,
                        help="Path to COCO val2014 images")
    parser.add_argument("--answers-file", type=str, required=True,
                        help="Output JSONL file path")
    parser.add_argument("--question", type=str,
                        default="Please describe this image in detail.",
                        help="Question/prompt for caption generation")
    parser.add_argument("--subset-size", type=int, default=500,
                        help="Number of images to evaluate (default: 500)")
    parser.add_argument("--seed", type=int, default=1994)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)

    # Generation arguments
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--visual_token_num", type=int, default=65)  # mPLUG-Owl2 default

    # Decoding strategy
    parser.add_argument("--decode", type=str, default="greedy",
                        choices=["greedy", "pai", "vista", "vti", "damo", "vcd"])

    # PAI arguments
    parser.add_argument("--pai-use-attn", action="store_true", default=True)
    parser.add_argument("--pai-alpha", type=float, default=0.2)
    parser.add_argument("--pai-use-cfg", action="store_true", default=False)
    parser.add_argument("--pai-gamma", type=float, default=2.0)

    # VISTA arguments
    parser.add_argument("--vista-vsv", action="store_true", default=False)
    parser.add_argument("--vista-vsv-lambda", type=float, default=0.1)
    parser.add_argument("--vista-sla", action="store_true", default=False)
    parser.add_argument("--vista-sla-layers", type=str, default="25,30")
    parser.add_argument("--vista-sla-alpha", type=float, default=0.3)

    # VTI arguments
    parser.add_argument("--vti-visual", action="store_true", default=True)
    parser.add_argument("--no-vti-visual", action="store_false", dest="vti_visual")
    parser.add_argument("--vti-textual", action="store_true", default=True)
    parser.add_argument("--no-vti-textual", action="store_false", dest="vti_textual")
    parser.add_argument("--vti-alpha-visual", type=float, default=0.9)
    parser.add_argument("--vti-alpha-textual", type=float, default=0.9)
    parser.add_argument("--vti-num-demos", type=int, default=50)
    parser.add_argument("--vti-demo-file", type=str, default="llava/decode/vti_demos.jsonl")
    parser.add_argument("--vti-data-dir", type=str, default=None)

    # DAMO arguments (Official ICLR 2025 hyperparameters - Table 6 mPLUG-Owl2 CHAIR/MME)
    parser.add_argument("--damo-alpha", type=float, default=0.7,
                        help="DAMO: Soft weight exponential decay (default: 0.7)")
    parser.add_argument("--damo-beta1", type=float, default=0.60,
                        help="DAMO: Weight for current hidden states (default: 0.60 for CHAIR)")
    parser.add_argument("--damo-beta2", type=float, default=0.80,
                        help="DAMO: Weight for aggregated hidden states (default: 0.80 for CHAIR)")
    parser.add_argument("--damo-tau", type=float, default=-0.30,
                        help="DAMO: Cosine similarity threshold (default: -0.30)")
    parser.add_argument("--damo-start-layer", type=int, default=16,
                        help="DAMO: Start layer for correction (default: 16)")

    # VCD arguments (CVPR 2024 Highlight - Section 4.1 & Appendix A)
    parser.add_argument("--vcd-alpha", type=float, default=1.0,
                        help="VCD contrastive weight α (paper: 1.0)")
    parser.add_argument("--vcd-beta", type=float, default=0.1,
                        help="VCD adaptive plausibility threshold β (paper: 0.1)")
    parser.add_argument("--vcd-noise-step", type=int, default=500,
                        help="VCD diffusion noise steps (paper: 500 for CHAIR)")
    parser.add_argument("--vcd-gamma", type=float, default=0.1,
                        help="VCD noise level per step γ (paper: 0.1)")

    args = parser.parse_args()
    eval_model(args)
