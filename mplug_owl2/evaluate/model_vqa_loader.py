"""
mPLUG-Owl2 POPE Evaluation Script with Hallucination Mitigation Methods

Supports:
- Greedy decoding
- PAI (Paying More Attention to Image)
- VISTA (Visual Information Steering)
- VTI (Visual and Textual Intervention)
- VCD (Visual Contrastive Decoding)
"""
import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid
import math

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

# Import decode methods - PAI, VISTA, VCD, DAMO from mplug_owl2, VTI from llava
from mplug_owl2.decode import PAIConfig, apply_pai_decode
from mplug_owl2.decode import DAMOConfig, apply_damo_decode
from mplug_owl2.decode import VISTAConfig, obtain_vsv, add_vsv_layers, remove_vsv_layers, add_logits_flag, remove_logits_flag
from mplug_owl2.decode import VCDConfig, prepare_vcd_inputs, vcd_generate
from mplug_owl2.decode import FFNWeakenConfig, apply_ffn_weaken
from llava.decode import VTIConfig, compute_vti_directions, apply_vti_decode


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def load_image(image_file):
    """Load and preprocess image for mPLUG-Owl2"""
    image = Image.open(image_file).convert("RGB")
    max_edge = max(image.size)
    image = image.resize((max_edge, max_edge))
    return image


def format_prompt(query, conv_mode="mplug_owl2"):
    """Format prompt for mPLUG-Owl2"""
    conv = conv_templates[conv_mode].copy()
    # Add image token and question
    prompt_text = f"{DEFAULT_IMAGE_TOKEN}{query.strip()}"
    conv.append_message(conv.roles[0], prompt_text)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt(), conv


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

    # Data
    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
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
            start_layer=args.pai_start_layer,
            end_layer=args.pai_end_layer,
        )
        print(f"[PAI] Config: alpha={pai_config.alpha}, cfg={pai_config.use_cfg}, gamma={pai_config.gamma}")

    # VISTA configuration
    vista_config = None
    if args.decode == 'vista':
        vista_config = VISTAConfig(
            use_vsv=args.vista_vsv,
            vsv_lambda=args.vista_vsv_lambda,
            vsv_layers=args.vista_vsv_layers,
            use_sla=args.vista_sla,
            sla_layers=args.vista_sla_layers,
            sla_alpha=args.vista_sla_alpha,
        )
        print(f"[VISTA] Config: vsv={vista_config.use_vsv}, lambda={vista_config.vsv_lambda}, sla={vista_config.use_sla}, sla_alpha={vista_config.sla_alpha}")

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
            num_trials=args.vti_num_trials,
            mask_ratio=args.vti_mask_ratio,
            visual_direction_path=args.vti_visual_path,
            textual_direction_path=args.vti_textual_path,
        )
        print(f"[VTI] Config: visual={vti_config.use_visual}, textual={vti_config.use_textual}")

        # Compute/load VTI directions
        print("[VTI] Computing/loading VTI directions...")
        visual_direction, textual_direction = compute_vti_directions(
            model, tokenizer, image_processor,
            demo_file=args.vti_demo_file,
            data_dir=args.vti_data_dir,
            vti_config=vti_config,
            conv_mode=args.conv_mode,
            model_type="mplug_owl2",
        )
        print(f"[VTI] Visual direction: {visual_direction.shape if visual_direction is not None else None}")
        print(f"[VTI] Textual direction: {textual_direction.shape if textual_direction is not None else None}")

        vti_cleanup = apply_vti_decode(model, visual_direction, textual_direction, vti_config)
        print("[VTI] VTI directions injected into model")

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

    # VCD configuration (Official CVPR 2024 Section 4.1)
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

    # FFN Weaken configuration
    ffn_weaken_cleanup = None
    if args.decode == 'ffn_weaken':
        ffn_weaken_config = FFNWeakenConfig(
            target_layer=args.ffn_weaken_layer,
            strength=args.ffn_weaken_strength,
        )
        ffn_weaken_cleanup = apply_ffn_weaken(model, ffn_weaken_config)
        print(f"[FFN-Weaken] Config: layer={ffn_weaken_config.target_layer}, "
              f"strength={ffn_weaken_config.strength}")

    # Inference loop
    for sample in tqdm(questions):
        idx = sample.get("question_id", 0)
        image_file = sample["image"]
        question = sample["text"]

        image_path = os.path.join(args.image_folder, image_file)
        image = load_image(image_path)
        image_tensor = process_images([image], image_processor).to(model.device, dtype=torch.float16)

        prompt, conv = format_prompt(question, args.conv_mode)
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        input_ids = input_ids.unsqueeze(0).to(model.device)

        pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        attention_mask = torch.ones_like(input_ids)

        stopping_criteria = KeywordsStoppingCriteria([conv.sep2], tokenizer, input_ids)

        # Apply PAI decoding if enabled
        logits_processor = None
        if pai_config is not None:
            # Construct uncond_input_ids (without image token) for CFG
            uncond_input_ids = None
            if pai_config.use_cfg:
                img_positions = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
                if len(img_positions) > 0:
                    img_idx = img_positions[0].item()
                    uncond_input_ids = torch.cat([
                        input_ids[:, :img_idx],
                        input_ids[:, img_idx + 1:]
                    ], dim=1)

            logits_processor = apply_pai_decode(
                model, input_ids, args.visual_token_num, pai_config,
                uncond_input_ids=uncond_input_ids
            )

        # Apply VISTA decoding if enabled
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

        # Apply SLA flags if enabled
        if vista_config is not None and vista_config.use_sla:
            add_logits_flag(model, True, vista_config.sla_layers, vista_config.sla_alpha)

        # DAMO: No runtime apply needed - momentum decoding is built into the model

        with torch.inference_mode():
            # VCD uses custom generation loop
            if vcd_config is not None:
                # Prepare distorted image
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
                    do_sample=True if args.temperature > 0 else False,
                    stopping_criteria=[stopping_criteria],
                    pad_token_id=pad_token_id,
                )
            else:
                generate_kwargs = {
                    'do_sample': True if args.temperature > 0 else False,
                    'temperature': args.temperature if args.temperature > 0 else None,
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

        # DAMO: No cleanup needed - momentum decoding is built into the model

        outputs = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()

        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({
            "question_id": idx,
            "prompt": question,
            "text": outputs,
            "answer_id": ans_id,
            "model_id": model_name,
            "metadata": {}
        }) + "\n")
        ans_file.flush()

    ans_file.close()

    # Cleanup VTI
    if vti_cleanup is not None:
        vti_cleanup()
        print("[VTI] VTI directions removed from model")

    # Cleanup DAMO
    if damo_cleanup is not None:
        damo_cleanup()
        print("[DAMO] DAMO hooks removed from model")

    # Cleanup FFN Weaken
    if ffn_weaken_cleanup is not None:
        ffn_weaken_cleanup()
        print("[FFN-Weaken] FFN restored to original")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="mplug_owl2")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--visual_token_num", type=int, default=65)  # mPLUG-Owl2 default

    # Decoding strategy
    parser.add_argument("--decode", type=str, default="greedy",
                        choices=["greedy", "pai", "vista", "vti", "damo", "vcd", "ffn_weaken"],
                        help="Decoding strategy")

    # PAI arguments (Official ECCV 2024 paper Section 5.1)
    parser.add_argument("--pai-use-attn", action="store_true", default=True)
    parser.add_argument("--pai-alpha", type=float, default=0.5,
                        help="Attention amplification (official: 0.5 for linear projector)")
    parser.add_argument("--pai-use-cfg", action="store_true", default=True,
                        help="Enable CFG (official: enabled)")
    parser.add_argument("--pai-no-cfg", action="store_false", dest="pai_use_cfg",
                        help="Disable CFG")
    parser.add_argument("--pai-gamma", type=float, default=1.1,
                        help="CFG gamma (official: 1.1)")
    parser.add_argument("--pai-start-layer", type=int, default=2)
    parser.add_argument("--pai-end-layer", type=int, default=32)

    # VISTA arguments
    parser.add_argument("--vista-vsv", action="store_true", default=False)
    parser.add_argument("--vista-vsv-lambda", type=float, default=0.1)
    parser.add_argument("--vista-vsv-layers", type=str, default=None)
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
    parser.add_argument("--vti-num-trials", type=int, default=50)
    parser.add_argument("--vti-mask-ratio", type=float, default=0.99)
    parser.add_argument("--vti-demo-file", type=str, default="llava/decode/vti_demos.jsonl")
    parser.add_argument("--vti-data-dir", type=str, default=None)
    parser.add_argument("--vti-visual-path", type=str, default=None)
    parser.add_argument("--vti-textual-path", type=str, default=None)

    # DAMO arguments (Official ICLR 2025 hyperparameters - Table 6)
    parser.add_argument("--damo-alpha", type=float, default=0.7,
                        help="Soft weight exponential decay (default: 0.7)")
    parser.add_argument("--damo-beta1", type=float, default=0.20,
                        help="Weight for current hidden states (default: 0.20)")
    parser.add_argument("--damo-beta2", type=float, default=0.40,
                        help="Weight for aggregated hidden states (default: 0.40)")
    parser.add_argument("--damo-tau", type=float, default=-0.30,
                        help="Cosine similarity threshold (default: -0.30)")
    parser.add_argument("--damo-start-layer", type=int, default=1,
                        help="Start layer for DAMO correction (default: 1)")

    # VCD arguments (Official CVPR 2024 Highlight Section 4.1)
    parser.add_argument("--vcd-alpha", type=float, default=1.0,
                        help="Contrastive decoding weight α (default: 1.0)")
    parser.add_argument("--vcd-beta", type=float, default=0.1,
                        help="Adaptive plausibility threshold β (default: 0.1)")
    parser.add_argument("--vcd-noise-step", type=int, default=999,
                        help="Diffusion noise steps (POPE: 999, CHAIR: 500)")
    parser.add_argument("--vcd-gamma", type=float, default=0.1,
                        help="Noise level per step γ (default: 0.1)")

    # FFN Weaken arguments (based on LLaVA ablation study)
    parser.add_argument("--ffn-weaken-layer", type=int, default=18,
                        help="Target layer for FFN weakening (default: 18)")
    parser.add_argument("--ffn-weaken-strength", type=float, default=0.6,
                        help="FFN weakening strength, 0.6 means reduce by 60%% (default: 0.6)")

    args = parser.parse_args()

    if args.vti_data_dir is None and args.image_folder:
        args.vti_data_dir = os.path.dirname(args.image_folder.rstrip('/'))

    eval_model(args)
