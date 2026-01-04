"""
CHAIR Evaluation - Caption Generation Script

Generates image captions for COCO images to be evaluated with CHAIR metrics.
Supports all decoding methods: greedy, PAI, VISTA, VTI, OPERA.

Usage:
    python -m llava.eval.model_chair \
        --model-path /path/to/llava-v1.5-7b \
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

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path

# Import decode methods
from llava.decode import PAIConfig, apply_pai_decode
from llava.decode import VISTAConfig, obtain_vsv, add_vsv_layers, remove_vsv_layers, add_logits_flag, remove_logits_flag
from llava.decode import VTIConfig, compute_vti_directions, apply_vti_decode
from llava.decode import OPERAConfig, compute_key_position, run_opera_generate
# DAMO: No import needed - uses pruning_method="damo" when loading model
from llava.decode import VCDConfig, prepare_vcd_inputs, vcd_generate
from llava.decode import FFNWeakenConfig, apply_ffn_weaken

from PIL import Image


def extract_image_id(image_file):
    """Extract image_id from filename (assuming COCO format: COCO_val2014_000000xxxxxx.jpg)"""
    if 'COCO' in image_file:
        return int(image_file.split('_')[-1].split('.')[0])
    else:
        # If not COCO format, try to extract numbers from filename
        numbers = re.findall(r'\d+', image_file)
        return int(numbers[-1]) if numbers else 0


def eval_model(args):
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)

    # Determine attention implementation
    attn_impl = args.attn_implementation
    if attn_impl is None and args.decode == "pai":
        attn_impl = "eager"
    if attn_impl:
        print(f"[INFO] Using {attn_impl} attention implementation")

    # DAMO uses modified LlamaModel with probability-space momentum decoding
    # DCLA uses modified LlamaModel with dynamic cross-layer aggregation
    pruning_method = None
    if args.decode == "damo":
        pruning_method = "damo"
        print(f"[DAMO] Using probability-space momentum decoding")
    elif args.decode == "dcla":
        pruning_method = "dcla"
        print(f"[DCLA] Using dynamic cross-layer aggregation")

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name,
        pruning_method=pruning_method,
        attn_implementation=attn_impl,
    )

    # Get all images from the folder
    image_files = [f for f in os.listdir(args.image_folder)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    # Sort for reproducibility
    image_files.sort()

    # Limit to subset_size if specified
    if args.subset_size > 0 and args.subset_size < len(image_files):
        random.seed(args.seed)
        image_files = random.sample(image_files, args.subset_size)
        image_files.sort()  # Sort again after sampling for reproducibility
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
        print(f"[VISTA] Config: vsv={vista_config.use_vsv}, lambda={vista_config.vsv_lambda}, sla={vista_config.use_sla}")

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
        )
        vti_cleanup = apply_vti_decode(model, visual_direction, textual_direction, vti_config)
        print(f"[VTI] Directions injected")

    # OPERA configuration
    opera_config = None
    if args.decode == 'opera':
        opera_config = OPERAConfig(
            scale_factor=args.opera_scale_factor,
            threshold=args.opera_threshold,
            num_attn_candidates=args.opera_num_attn_candidates,
            penalty_weights=args.opera_penalty_weights,
            num_beams=args.opera_num_beams,
            max_new_tokens=args.max_new_tokens,
        )
        print(f"[OPERA] Config: scale_factor={opera_config.scale_factor}, threshold={opera_config.threshold}")

    # DAMO: Set hyperparameters on model (read by modeling_llama_damo.py in forward())
    if args.decode == 'damo':
        model.damo_params = {
            "alpha": args.damo_alpha,
            "beta1": args.damo_beta1,
            "beta2": args.damo_beta2,
            "tau": args.damo_tau,
            "start_layer": args.damo_start_layer,
        }
        print(f"[DAMO] Config: alpha={args.damo_alpha}, beta1={args.damo_beta1}, "
              f"beta2={args.damo_beta2}, tau={args.damo_tau}, start_layer={args.damo_start_layer}")

    # VCD configuration (Official CVPR 2024 hyperparameters - Section 4.1):
    #   cd_alpha=1.0, cd_beta=0.1, noise_step=500
    vcd_config = None
    if args.decode == 'vcd':
        vcd_config = VCDConfig(
            cd_alpha=args.vcd_alpha,
            cd_beta=args.vcd_beta,
            noise_step=args.vcd_noise_step,
            gamma=args.vcd_gamma,
        )
        print(f"[VCD] Config: cd_alpha={vcd_config.cd_alpha}, cd_beta={vcd_config.cd_beta}, "
              f"noise_step={vcd_config.noise_step}, gamma={vcd_config.gamma}")

    # FFN Weaken configuration (Based on residual analysis report)
    # Layer 18 FFN is the key decision layer
    ffn_weaken_cleanup = None
    if args.decode == 'ffn_weaken':
        ffn_config = FFNWeakenConfig(
            target_layer=args.ffn_weaken_layer,
            strength=args.ffn_weaken_strength,
        )
        ffn_weaken_cleanup = apply_ffn_weaken(model, ffn_config)
        print(f"[FFN-Weaken] Config: target_layer={ffn_config.target_layer}, "
              f"strength={ffn_config.strength}")

    # DCLA: Set hyperparameters on model (read by modeling_llama_dcla.py in forward())
    if args.decode == 'dcla':
        model.dcla_params = {
            "tau": args.dcla_tau,
            "alpha": args.dcla_alpha,
        }
        print(f"[DCLA] Config: tau={args.dcla_tau}, alpha={args.dcla_alpha}")

    # Generate captions
    for image_file in tqdm(image_files, desc="Generating captions"):
        image_id = extract_image_id(image_file)
        image_path = os.path.join(args.image_folder, image_file)

        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"[WARN] Failed to load {image_file}: {e}")
            continue

        image_tensor = process_images([image], image_processor, model.config)[0]

        # Prepare prompt
        qs = args.question
        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        image_tensor = image_tensor.unsqueeze(0).half().cuda()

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
                    torch.stack([visual_vector], dim=1).cuda(),
                    [vista_config.vsv_lambda],
                )
                vista_cleanup = True

        # Apply VISTA SLA
        if vista_config is not None and vista_config.use_sla:
            add_logits_flag(model, True, vista_config.sla_layers, vista_config.sla_alpha)

        # DAMO: No runtime apply needed - momentum decoding is built into the model

        with torch.inference_mode():
            if opera_config is not None:
                # OPERA decoding (standalone implementation)
                key_position = compute_key_position(
                    input_ids, IMAGE_TOKEN_INDEX, args.visual_token_num
                )
                output_ids = run_opera_generate(
                    model,
                    input_ids,
                    key_position,
                    opera_config,
                    images=image_tensor,
                    image_sizes=[image.size],
                )
            elif vcd_config is not None:
                # VCD decoding (Visual Contrastive Decoding)
                # Create distorted image
                distorted_image = prepare_vcd_inputs(image_tensor, vcd_config)

                # Record input length to extract only generated tokens later
                input_token_len = input_ids.shape[1]

                output_ids = vcd_generate(
                    model,
                    input_ids,
                    images=image_tensor,
                    images_cd=distorted_image,
                    vcd_config=vcd_config,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature if args.temperature > 0 else 1.0,
                    top_p=args.top_p if args.top_p else 1.0,
                    do_sample=args.temperature > 0,
                    image_sizes=[image.size],
                )
                # Extract only the generated tokens (skip input_ids which contain IMAGE_TOKEN_INDEX)
                output_ids = output_ids[:, input_token_len:]
            else:
                # Standard decoding
                generate_kwargs = {
                    'do_sample': True if args.temperature > 0 else False,
                    'temperature': args.temperature,
                    'top_p': args.top_p,
                    'num_beams': args.num_beams,
                    'max_new_tokens': args.max_new_tokens,
                    'use_cache': True,
                }
                if logits_processor is not None:
                    generate_kwargs['logits_processor'] = logits_processor

                output_ids, _ = model.generate(
                    input_ids,
                    images=image_tensor,
                    image_sizes=[image.size],
                    **generate_kwargs
                )

        # Cleanup VISTA
        if vista_cleanup:
            remove_vsv_layers(model)
        if vista_config is not None and vista_config.use_sla:
            remove_logits_flag(model)

        # DAMO: No cleanup needed - momentum decoding is built into the model

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

        # Write in CHAIR format: {"image_id": int, "caption": str}
        ans_file.write(json.dumps({"image_id": image_id, "caption": outputs}) + "\n")
        ans_file.flush()

    ans_file.close()

    # Cleanup VTI
    if vti_cleanup is not None:
        vti_cleanup()

    # Cleanup FFN Weaken
    if ffn_weaken_cleanup is not None:
        ffn_weaken_cleanup()

    print(f"[INFO] Captions saved to {answers_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Model arguments
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--attn-implementation", type=str, default=None,
                        choices=["eager", "sdpa", "flash_attention_2"])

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
    parser.add_argument("--num-chunks", type=int, default=1,
                        help="Number of chunks for parallel processing")
    parser.add_argument("--chunk-idx", type=int, default=0,
                        help="Index of current chunk")

    # Generation arguments
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--visual_token_num", type=int, default=576)

    # Decoding strategy
    parser.add_argument("--decode", type=str, default="greedy",
                        choices=["greedy", "pai", "vista", "vti", "opera", "damo", "vcd", "ffn_weaken", "dcla"])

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
    parser.add_argument("--vti-textual", action="store_true", default=True)
    parser.add_argument("--vti-alpha-visual", type=float, default=0.9)
    parser.add_argument("--vti-alpha-textual", type=float, default=0.9)
    parser.add_argument("--vti-num-demos", type=int, default=50)
    parser.add_argument("--vti-demo-file", type=str, default="llava/decode/vti_demos.jsonl")
    parser.add_argument("--vti-data-dir", type=str, default=None)

    # OPERA arguments
    parser.add_argument("--opera-scale-factor", type=float, default=50.0)
    parser.add_argument("--opera-threshold", type=int, default=15)
    parser.add_argument("--opera-num-attn-candidates", type=int, default=5)
    parser.add_argument("--opera-penalty-weights", type=float, default=1.0)
    parser.add_argument("--opera-num-beams", type=int, default=5)

    # DAMO arguments (Official ICLR 2025 hyperparameters - Table 6 LLaVA POPE)
    parser.add_argument("--damo-alpha", type=float, default=0.7,
                        help="DAMO: Soft weight exponential decay (default: 0.7)")
    parser.add_argument("--damo-beta1", type=float, default=0.20,
                        help="DAMO: Weight for current hidden states (default: 0.20)")
    parser.add_argument("--damo-beta2", type=float, default=0.40,
                        help="DAMO: Weight for aggregated hidden states (default: 0.40)")
    parser.add_argument("--damo-tau", type=float, default=-0.30,
                        help="DAMO: Cosine similarity threshold (default: -0.30)")
    parser.add_argument("--damo-start-layer", type=int, default=16,
                        help="DAMO: Layer to start applying correction (default: 16)")

    # VCD arguments (Official CVPR 2024 hyperparameters - Section 4.1)
    parser.add_argument("--vcd-alpha", type=float, default=1.0,
                        help="VCD: Contrastive decoding weight α (default: 1.0)")
    parser.add_argument("--vcd-beta", type=float, default=0.1,
                        help="VCD: Adaptive plausibility threshold β (default: 0.1)")
    parser.add_argument("--vcd-noise-step", type=int, default=500,
                        help="VCD: Diffusion noise steps (default: 500, use 999 for POPE)")
    parser.add_argument("--vcd-gamma", type=float, default=0.1,
                        help="VCD: Noise level per step γ (default: 0.1)")

    # FFN Weaken arguments (Based on residual analysis report)
    parser.add_argument("--ffn-weaken-layer", type=int, default=18,
                        help="FFN Weaken: Target layer for FFN weakening (default: 18)")
    parser.add_argument("--ffn-weaken-strength", type=float, default=0.5,
                        help="FFN Weaken: Weakening strength, 0.5 = reduce by 50%% (default: 0.5)")

    # DCLA arguments (Dynamic Cross-Layer Aggregation)
    parser.add_argument("--dcla-tau", type=float, default=0.7,
                        help="DCLA: Cosine similarity threshold (default: 0.7)")
    parser.add_argument("--dcla-alpha", type=float, default=0.89,
                        help="DCLA: Mixing weight for current layer (default: 0.89)")

    args = parser.parse_args()
    eval_model(args)
