import argparse
import torch
import os
import json
import time
from tqdm import tqdm
import shortuuid

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.decode import PAIConfig, apply_pai_decode
from llava.decode import VISTAConfig, obtain_vsv, add_vsv_layers, remove_vsv_layers, add_logits_flag, remove_logits_flag
from llava.decode import VTIConfig, compute_vti_directions, apply_vti_decode
from llava.decode import OPERAConfig, compute_key_position, run_opera_generate
# DAMO: No decode import needed - use pruning_method="damo" when loading model
from llava.decode import VCDConfig, prepare_vcd_inputs, vcd_generate
# TODO: VCLS files not committed
# from llava.decode import VCLSConfig, apply_vcls_decode, print_vcls_config
# FFN Weaken: Layer 18 FFN weakening
from llava.decode import FFNWeakenConfig, apply_ffn_weaken
# SPIN: Selective Pruning of Image-attending Heads
from llava.decode import SPINConfig, apply_spin, update_spin_indices
# DoLa: Decoding by Contrasting Layers (ICLR 2024)
from llava.decode import DoLaConfig, dola_generate
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from torch.utils.data import Dataset, DataLoader

from PIL import Image
import math


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config):
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        qs = line["text"]
        if self.model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image = Image.open(os.path.join(self.image_folder, image_file)).convert('RGB')
        image_tensor = process_images([image], self.image_processor, self.model_config)[0]

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')

        return input_ids, image_tensor, image.size

    def __len__(self):
        return len(self.questions)


def collate_fn(batch):
    input_ids, image_tensors, image_sizes = zip(*batch)
    input_ids = torch.stack(input_ids, dim=0)
    image_tensors = torch.stack(image_tensors, dim=0)
    return input_ids, image_tensors, image_sizes


# DataLoader
def create_data_loader(questions, image_folder, tokenizer, image_processor, model_config, batch_size=1, num_workers=4):
    assert batch_size == 1, "batch_size must be 1"
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config)
    data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=collate_fn)
    return data_loader


def eval_model(args):
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)

    # Determine attention implementation
    # PAI and SPIN require eager attention (not SDPA/Flash) to modify attention weights
    attn_impl = args.attn_implementation
    if attn_impl is None and args.decode == "pai":
        attn_impl = "eager"  # PAI requires eager attention
    if attn_impl is None and args.decode == "spin":
        attn_impl = "eager"  # SPIN requires eager attention
    if attn_impl:
        print(f"[INFO] Using {attn_impl} attention implementation")

    # Determine pruning method
    # DAMO uses modified LlamaModel with probability-space momentum decoding
    pruning_method = args.pruning_method
    if args.decode == "damo":
        pruning_method = "damo"
        print(f"[DAMO] Using probability-space momentum decoding")
    elif args.decode == "ild":
        pruning_method = "ild"
        print(f"[ILD] Using Iterative Latent Denoising")
    elif args.decode == "seeme":
        pruning_method = "seeme"
        print(f"[SeeMe] Using two-stage visual token selection and fusion")
    elif args.decode == "dcla":
        pruning_method = "dcla"
        print(f"[DCLA] Using Dynamic Cross-Layer Aggregation")

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name,
        pruning_method=pruning_method,
        visual_token_num=args.visual_token_num,
        attn_implementation=attn_impl,
    )

    # Data
    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
        args.conv_mode = args.conv_mode + '_mmtag'
        print(f'It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {args.conv_mode}.')

    data_loader = create_data_loader(questions, args.image_folder, tokenizer, image_processor, model.config)

    # PAI configuration (only used when --decode pai)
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

    # VISTA configuration (only used when --decode vista)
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

    # VTI configuration (only used when --decode vti)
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

        # Pre-compute or load VTI directions (done once for all samples)
        print("[VTI] Computing/loading VTI directions...")
        visual_direction, textual_direction = compute_vti_directions(
            model, tokenizer, image_processor,
            demo_file=args.vti_demo_file,
            data_dir=args.vti_data_dir,
            vti_config=vti_config,
            conv_mode=args.conv_mode,
        )
        print(f"[VTI] Visual direction: {visual_direction.shape if visual_direction is not None else None}")
        print(f"[VTI] Textual direction: {textual_direction.shape if textual_direction is not None else None}")

        # Apply VTI (inject directions into model)
        vti_cleanup = apply_vti_decode(model, visual_direction, textual_direction, vti_config)
        print("[VTI] VTI directions injected into model")

    # OPERA configuration (only used when --decode opera)
    opera_config = None
    opera_cleanup = None
    if args.decode == 'opera':
        opera_config = OPERAConfig(
            scale_factor=args.opera_scale_factor,
            threshold=args.opera_threshold,
            num_attn_candidates=args.opera_num_attn_candidates,
            penalty_weights=args.opera_penalty_weights,
            num_beams=args.opera_num_beams,
            max_new_tokens=args.max_new_tokens,
        )
        print(f"[OPERA] Config: scale_factor={opera_config.scale_factor}, threshold={opera_config.threshold}, "
              f"num_attn_candidates={opera_config.num_attn_candidates}, num_beams={opera_config.num_beams}")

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

    # ILD: Initialize denoiser and inject into model
    if args.decode == 'ild':
        from llava.decode import ILDConfig, IterativeLatentDenoiser

        ild_config = ILDConfig(
            critical_layers=args.ild_critical_layers,
            denoise_steps=args.ild_denoise_steps,
            base_strength=args.ild_base_strength,
            momentum=args.ild_momentum,
            noise_threshold=args.ild_noise_threshold,
        )

        # Initialize denoiser
        denoiser = IterativeLatentDenoiser(model, tokenizer, ild_config.to_dict())

        # Inject into model
        model.model.set_denoiser(denoiser)

        print(f"[ILD] Config: {ild_config}")
        print(f"[ILD] Denoiser initialized and injected into model")

    # VCD configuration (only used when --decode vcd)
    # Official CVPR 2024 hyperparameters (Section 4.1):
    #   cd_alpha=1.0, cd_beta=0.1, noise_step=999 (for POPE)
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

    # TODO: VCLS files not committed
    # vcls_config = None
    # if args.decode == 'vcls':
    #     critical_layers = [int(x.strip()) for x in args.vcls_layers.split(',')]
    #     vcls_config = VCLSConfig(
    #         critical_layers=critical_layers,
    #         base_strength=args.vcls_strength,
    #         null_image_type=args.vcls_null_type,
    #         conditional_steer=args.vcls_conditional,
    #         task_type=args.vcls_task_type,
    #     )
    #     print_vcls_config(vcls_config)

    # FFN Weaken configuration (only used when --decode ffn_weaken)
    # Based on residual analysis: Layer 18 FFN is the key decision layer
    ffn_weaken_cleanup = None
    if args.decode == 'ffn_weaken':
        ffn_config = FFNWeakenConfig(
            target_layer=args.ffn_weaken_layer,
            strength=args.ffn_weaken_strength,
        )
        ffn_weaken_cleanup = apply_ffn_weaken(model, ffn_config)
        print(f"[FFN-Weaken] Config: target_layer={ffn_config.target_layer}, "
              f"strength={ffn_config.strength}")

    # SeeMe configuration (only used when --decode seeme)
    # Two-stage visual token selection and fusion (ICML 2026)
    if args.decode == 'seeme':
        model.seeme_params = {
            "K": args.seeme_k,
            "retain_ratio": args.seeme_retain_ratio,
            "top_k": args.seeme_top_k,
            "select_n": args.seeme_select_n,
            "attention_mode": args.seeme_attention_mode,
        }
        print(f"[SeeMe] Config: K={args.seeme_k}, retain_ratio={args.seeme_retain_ratio}, "
              f"top_k={args.seeme_top_k}, select_n={args.seeme_select_n}, "
              f"attention_mode={args.seeme_attention_mode}")

    # DCLA configuration (only used when --decode dcla)
    # Dynamic Cross-Layer Aggregation
    if args.decode == 'dcla':
        model.dcla_params = {
            "tau": args.dcla_tau,
            "alpha": args.dcla_alpha,
            "aggregator_alpha": args.dcla_aggregator_alpha,
        }
        print(f"[DCLA] Config: tau={args.dcla_tau}, alpha={args.dcla_alpha}, "
              f"aggregator_alpha={args.dcla_aggregator_alpha}")

    # SPIN configuration (only used when --decode spin)
    # Selective Pruning of Image-attending Heads
    spin_config = None
    spin_cleanup = None
    if args.decode == 'spin':
        spin_config = SPINConfig(
            routed_head=args.spin_routed_head,
            small_num_mask=args.spin_small_num_mask,
            start_layer=args.spin_start_layer,
            end_layer=args.spin_end_layer,
        )
        print(f"[SPIN] Config: routed_head={spin_config.routed_head}, "
              f"small_num_mask={spin_config.small_num_mask}, "
              f"start_layer={spin_config.start_layer}, end_layer={spin_config.end_layer}")

    # DoLa configuration (only used when --decode dola)
    # Decoding by Contrasting Layers (ICLR 2024)
    dola_config = None
    if args.decode == 'dola':
        candidate_layers = [int(x) for x in args.dola_candidate_layers.split(',')]
        dola_config = DoLaConfig(
            mature_layer=args.dola_mature_layer,
            premature_layer=args.dola_premature_layer,
            candidate_premature_layers=candidate_layers,
            relative_top=args.dola_relative_top,
            mode='static' if args.dola_premature_layer is not None else 'dynamic',
        )
        print(f"[DoLa] Config: mature_layer={dola_config.mature_layer}, "
              f"mode={dola_config.mode}, relative_top={dola_config.relative_top}")
        if dola_config.mode == 'static':
            print(f"[DoLa] Static mode: premature_layer={dola_config.premature_layer}")
        else:
            print(f"[DoLa] Dynamic mode: candidate_layers={dola_config.candidate_premature_layers}")

    # ========== Performance Tracking Variables ==========
    # Reference: STAR-Pro-LLaVA performance measurement
    total_tokens_generated = 0
    total_end_to_end_time = 0.0
    performance_samples = 0
    warmup_samples = 50  # First N samples for GPU warmup, not counted in statistics
    baseline_memory = 0  # GPU memory baseline (model weights), set after warmup
    total_inference_memory = 0.0  # Cumulative inference memory (peak - baseline)
    max_inference_memory = 0.0  # Max inference memory across all samples

    # Progress bar control
    show_progress = os.environ.get('ENABLE_DEBUG', '0') == '1'
    data_bar = tqdm(zip(data_loader, questions), total=len(questions), disable=not show_progress)
    data_num = 0

    for (input_ids, image_tensors, image_sizes), line in data_bar:
        idx = line["question_id"]
        cur_prompt = line["text"]

        input_ids = input_ids.to(device='cuda', non_blocking=True)
        image_tensors = image_tensors.to(dtype=torch.float16, device='cuda', non_blocking=True)

        # Apply PAI decoding if enabled
        logits_processor = None
        if pai_config is not None:
            logits_processor = apply_pai_decode(
                model, input_ids, args.visual_token_num, pai_config
            )

        # Apply VISTA decoding if enabled
        vista_cleanup = None
        if vista_config is not None and vista_config.use_vsv:
            # Prepare negative prompt (without image)
            img_positions = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
            if len(img_positions) > 0:
                img_idx = img_positions[0].item()
                # Remove image token for negative prompt
                neg_input_ids = torch.cat([
                    input_ids[:, :img_idx],
                    input_ids[:, img_idx + 1:]
                ], dim=1)

                neg_kwargs = {"input_ids": neg_input_ids, "images": None}
                pos_kwargs = {"input_ids": input_ids, "images": image_tensors}

                # Compute VSV
                visual_vector, _ = obtain_vsv(model, [[neg_kwargs, pos_kwargs]])

                # Add VSV layers
                add_vsv_layers(
                    model,
                    torch.stack([visual_vector], dim=1).cuda(),
                    [vista_config.vsv_lambda],
                    tar_layers=vista_config.vsv_layers
                )
                vista_cleanup = True

        # Apply SLA flags if enabled
        if vista_config is not None and vista_config.use_sla:
            add_logits_flag(model, True, vista_config.sla_layers, vista_config.sla_alpha)

        # Apply SPIN if enabled
        if spin_config is not None:
            # Find image token position
            img_positions = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
            if len(img_positions) > 0:
                img_start_idx = img_positions[0].item()
                img_end_idx = img_start_idx + args.visual_token_num
                # Apply or update SPIN
                if spin_cleanup is None:
                    spin_cleanup = apply_spin(model, img_start_idx, img_end_idx, spin_config)
                else:
                    update_spin_indices(model, img_start_idx, img_end_idx, spin_config)

        # DAMO: No runtime apply needed - momentum decoding is built into the model

        # TODO: VCLS files not committed
        # vcls_cleanup = None
        # if vcls_config is not None:
        #     _, vcls_cleanup = apply_vcls_decode(
        #         model=model,
        #         input_ids=input_ids,
        #         image_tensor=image_tensors,
        #         vcls_config=vcls_config,
        #         image_sizes=list(image_sizes),
        #         question=cur_prompt,
        #     )

        with torch.inference_mode():
            # ========== Warmup and Latency Tracking ==========
            # Enable latency tracking after warmup period
            if data_num == warmup_samples:
                model.start_latency = True
                # Clear CUDA cache to get accurate baseline (only model weights)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                # Record baseline memory - use memory_reserved() to match nvitop
                baseline_memory = torch.cuda.memory_reserved()
                print(f"\n[Perf] Warmup complete ({warmup_samples} samples). Starting performance measurement.")
                print(f"[Perf] Baseline GPU memory: {baseline_memory / 1024**3:.2f} GB")

            # Measure end-to-end time
            start_time = time.time()

            # Reset peak memory before each inference to measure per-sample peak
            if data_num >= warmup_samples:
                torch.cuda.reset_peak_memory_stats()

            # OPERA decoding (standalone implementation)
            if opera_config is not None:
                # Compute key positions for OPERA
                key_position = compute_key_position(
                    input_ids, IMAGE_TOKEN_INDEX, args.visual_token_num
                )

                # Use standalone OPERA implementation
                output_ids = run_opera_generate(
                    model,
                    input_ids,
                    key_position,
                    opera_config,
                    images=image_tensors,
                    image_sizes=image_sizes,
                )
                visual_token_num = args.visual_token_num
            elif vcd_config is not None:
                # VCD decoding (Visual Contrastive Decoding)
                # Create distorted image
                distorted_image = prepare_vcd_inputs(image_tensors, vcd_config)

                # Record input length to extract only generated tokens later
                input_token_len = input_ids.shape[1]

                output_ids = vcd_generate(
                    model,
                    input_ids,
                    images=image_tensors,
                    images_cd=distorted_image,
                    vcd_config=vcd_config,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature if args.temperature > 0 else 1.0,
                    top_p=args.top_p if args.top_p else 1.0,
                    do_sample=args.temperature > 0,
                    image_sizes=image_sizes,
                )
                # Extract only the generated tokens (skip input_ids which contain IMAGE_TOKEN_INDEX)
                output_ids = output_ids[:, input_token_len:]
                visual_token_num = args.visual_token_num
            elif dola_config is not None:
                # DoLa decoding (Decoding by Contrasting Layers)
                input_token_len = input_ids.shape[1]

                output_ids, premature_dist = dola_generate(
                    model,
                    input_ids,
                    dola_config,
                    images=image_tensors,
                    image_sizes=image_sizes,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature if args.temperature > 0 else 0.0,
                    top_p=args.top_p if args.top_p else 1.0,
                    do_sample=args.temperature > 0,
                )
                # Extract only the generated tokens
                output_ids = output_ids[:, input_token_len:]
                visual_token_num = args.visual_token_num
            else:
                # Standard decoding (greedy, sampling, beam, pai, vista, vti)
                # Build generate kwargs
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

                # Add SeeMe parameters if using seeme decoding
                if args.decode == 'seeme':
                    generate_kwargs['K'] = args.seeme_k
                    generate_kwargs['retain_ratio'] = args.seeme_retain_ratio
                    generate_kwargs['top_k'] = args.seeme_top_k
                    generate_kwargs['select_n'] = args.seeme_select_n

                output_ids, visual_token_num = model.generate(
                    input_ids,
                    images=image_tensors,
                    image_sizes=image_sizes,
                    **generate_kwargs)

            # Record end-to-end time
            end_time = time.time()
            end_to_end_time = end_time - start_time

            if hasattr(model.model, 'visual_token_num'):
                visual_token_num = model.model.visual_token_num

            # Track performance metrics after warmup
            if data_num >= warmup_samples:
                num_tokens = output_ids.shape[1]
                total_tokens_generated += num_tokens
                total_end_to_end_time += end_to_end_time
                performance_samples += 1

            # GPU memory usage - measure inference overhead (peak - baseline)
            if data_num >= warmup_samples:
                torch.cuda.synchronize()
                peak_memory = torch.cuda.max_memory_reserved()
                inference_memory = (peak_memory - baseline_memory) / 1024**3  # GB
                total_inference_memory += inference_memory
                max_inference_memory = max(max_inference_memory, inference_memory)
                gpu_display = f"{peak_memory / 1024**3:.2f}GB"
            else:
                gpu_display = f"{torch.cuda.memory_reserved() / 1024**3:.2f}GB"

            # Update progress bar with performance info
            throughput_info = {"vtn": visual_token_num, "gpu": gpu_display}
            if performance_samples > 0 and total_end_to_end_time > 0:
                throughput_info["img/s"] = f"{performance_samples / total_end_to_end_time:.2f}"
            data_bar.set_postfix(**throughput_info)
            data_num += 1

        # Cleanup VISTA
        if vista_cleanup:
            remove_vsv_layers(model)
        if vista_config is not None and vista_config.use_sla:
            remove_logits_flag(model)

        # TODO: VCLS files not committed
        # if vcls_cleanup is not None:
        #     vcls_cleanup()

        # DAMO: No cleanup needed - momentum decoding is built into the model

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": cur_prompt,
                                   "text": outputs,
                                   "answer_id": ans_id,
                                   "model_id": model_name,
                                   "metadata": {}}) + "\n")
        ans_file.flush()
    ans_file.close()

    # Cleanup VTI (remove injected directions)
    if vti_cleanup is not None:
        vti_cleanup()
        print("[VTI] VTI directions removed from model")

    # Cleanup FFN Weaken
    if ffn_weaken_cleanup is not None:
        ffn_weaken_cleanup()

    # Cleanup SPIN
    if spin_cleanup is not None:
        spin_cleanup()
        print("[SPIN] SPIN modifications removed from model")

    # ========== Performance Metrics Summary ==========
    print("\n" + "="*70)
    print("Performance Metrics Summary")
    print("="*70)

    # Latency (measured inside model.forward())
    print("\n[Latency Metrics]")
    if performance_samples > 0 and hasattr(model, 'prefill_latency'):
        avg_prefill = model.prefill_latency / performance_samples
        avg_decode = model.decode_latency / performance_samples
        avg_total = avg_prefill + avg_decode
        print(f"  Prefill latency (avg): {avg_prefill:.2f} ms")
        print(f"  Decode latency (avg): {avg_decode:.2f} ms")
        print(f"  Total latency (avg): {avg_total:.2f} ms")
        print(f"  End-to-end time (avg): {(total_end_to_end_time / performance_samples) * 1000:.2f} ms")
    else:
        print(f"  No latency data (need > {warmup_samples} samples for warmup)")

    # GPU Memory (using memory_reserved to match nvitop)
    print("\n[GPU Memory]")
    print(f"  Baseline: {baseline_memory / 1024**3:.2f} GB")
    print(f"  Peak: {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB")
    if performance_samples > 0:
        avg_inference_memory = total_inference_memory / performance_samples
        print(f"  Inference overhead (avg): {avg_inference_memory:.2f} GB")
        print(f"  Inference overhead (max): {max_inference_memory:.2f} GB")

    # Throughput
    print("\n[Throughput]")
    if performance_samples > 0 and total_end_to_end_time > 0:
        tokens_per_sec = total_tokens_generated / total_end_to_end_time
        images_per_sec = performance_samples / total_end_to_end_time
        sec_per_image = total_end_to_end_time / performance_samples
        print(f"  Tokens/second: {tokens_per_sec:.2f}")
        print(f"  Images/second: {images_per_sec:.2f}")
        print(f"  Seconds/image: {sec_per_image:.4f}")
        print(f"  Total samples measured: {performance_samples}")
    else:
        print("  No throughput data collected")

    # Decoding method info
    print(f"\n[Config]")
    print(f"  Decoding method: {args.decode}")
    print(f"  Visual token num: {args.visual_token_num}")
    print(f"  Max new tokens: {args.max_new_tokens}")

    print("\n" + "="*70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--pruning_method", type=str, default=None)
    parser.add_argument("--visual_token_num", type=int, default=576)
    parser.add_argument("--attn-implementation", type=str, default=None,
                        choices=["eager", "sdpa", "flash_attention_2"],
                        help="Attention implementation: eager, sdpa, or flash_attention_2. "
                             "PAI requires 'eager'. If not set, defaults to 'eager' for PAI.")
    # Decoding strategy
    parser.add_argument("--decode", type=str, default="greedy",
                        choices=["greedy", "sampling", "beam", "pai", "vista", "vti", "opera", "damo", "vcd", "ild", "vcls", "ffn_weaken", "seeme", "spin", "dola", "dcla"],
                        help="Decoding strategy: greedy, sampling, beam, pai, vista, vti, opera, damo, vcd, ild, vcls, ffn_weaken, seeme, spin, dola, or dcla")
    # PAI-specific arguments (Official ECCV 2024 paper Section 5.1)
    parser.add_argument("--pai-use-attn", action="store_true", default=True,
                        help="PAI: Enable attention intervention")
    parser.add_argument("--pai-alpha", type=float, default=0.5,
                        help="PAI: Attention amplification (official: 0.5 for LLaVA)")
    parser.add_argument("--pai-use-cfg", action="store_true", default=True,
                        help="PAI: Enable CFG logits refinement (official: enabled)")
    parser.add_argument("--pai-no-cfg", action="store_false", dest="pai_use_cfg",
                        help="PAI: Disable CFG")
    parser.add_argument("--pai-gamma", type=float, default=1.1,
                        help="PAI: CFG guidance scale (official: 1.1)")
    parser.add_argument("--pai-start-layer", type=int, default=2,
                        help="PAI: Starting layer for modification")
    parser.add_argument("--pai-end-layer", type=int, default=32,
                        help="PAI: Ending layer for modification")
    # VISTA-specific arguments (only used when --decode vista)
    parser.add_argument("--vista-vsv", action="store_true", default=False,
                        help="VISTA: Enable Visual Steering Vector")
    parser.add_argument("--vista-vsv-lambda", type=float, default=0.1,
                        help="VISTA: VSV injection strength")
    parser.add_argument("--vista-vsv-layers", type=str, default=None,
                        help="VISTA: Target layers for VSV, e.g., '2,32' (default: all)")
    parser.add_argument("--vista-sla", action="store_true", default=False,
                        help="VISTA: Enable Self-Logits Augmentation")
    parser.add_argument("--vista-sla-layers", type=str, default="25,30",
                        help="VISTA: Early layers for SLA")
    parser.add_argument("--vista-sla-alpha", type=float, default=0.3,
                        help="VISTA: SLA mix weight")
    # VTI-specific arguments (only used when --decode vti)
    parser.add_argument("--vti-visual", action="store_true", default=True,
                        help="VTI: Enable Visual direction injection")
    parser.add_argument("--no-vti-visual", action="store_false", dest="vti_visual",
                        help="VTI: Disable Visual direction injection")
    parser.add_argument("--vti-textual", action="store_true", default=True,
                        help="VTI: Enable Textual direction injection")
    parser.add_argument("--no-vti-textual", action="store_false", dest="vti_textual",
                        help="VTI: Disable Textual direction injection")
    parser.add_argument("--vti-alpha-visual", type=float, default=0.9,
                        help="VTI: Visual direction injection strength")
    parser.add_argument("--vti-alpha-textual", type=float, default=0.9,
                        help="VTI: Textual direction injection strength")
    parser.add_argument("--vti-num-demos", type=int, default=50,
                        help="VTI: Number of demos for direction computation")
    parser.add_argument("--vti-num-trials", type=int, default=50,
                        help="VTI: Number of corrupted versions per image")
    parser.add_argument("--vti-mask-ratio", type=float, default=0.99,
                        help="VTI: Image patch mask ratio")
    parser.add_argument("--vti-demo-file", type=str, default="llava/decode/vti_demos.jsonl",
                        help="VTI: Demo file path")
    parser.add_argument("--vti-data-dir", type=str, default=None,
                        help="VTI: COCO data directory (default: same as --image-folder parent)")
    parser.add_argument("--vti-visual-path", type=str, default=None,
                        help="VTI: Pre-computed visual direction file path")
    parser.add_argument("--vti-textual-path", type=str, default=None,
                        help="VTI: Pre-computed textual direction file path")
    # OPERA-specific arguments (only used when --decode opera)
    parser.add_argument("--opera-scale-factor", type=float, default=50.0,
                        help="OPERA: Scale factor for attention weights")
    parser.add_argument("--opera-threshold", type=int, default=15,
                        help="OPERA: Threshold for triggering retrospection")
    parser.add_argument("--opera-num-attn-candidates", type=int, default=5,
                        help="OPERA: Number of candidates to evaluate per step")
    parser.add_argument("--opera-penalty-weights", type=float, default=1.0,
                        help="OPERA: Weight for penalty scores")
    parser.add_argument("--opera-num-beams", type=int, default=5,
                        help="OPERA: Number of beams for beam search (must be >= 2)")
    # DAMO-specific arguments (only used when --decode damo)
    # Official ICLR 2025 hyperparameters (Table 6 - LLaVA POPE):
    #   alpha=0.7, beta1=0.20, beta2=0.40, tau=-0.30
    parser.add_argument("--damo-alpha", type=float, default=0.7,
                        help="DAMO: Soft weight exponential decay (default: 0.7)")
    parser.add_argument("--damo-beta1", type=float, default=0.20,
                        help="DAMO: Weight for current hidden states (default: 0.20)")
    parser.add_argument("--damo-beta2", type=float, default=0.40,
                        help="DAMO: Weight for aggregated hidden states (default: 0.40)")
    parser.add_argument("--damo-tau", type=float, default=-0.30,
                        help="DAMO: Cosine similarity threshold, can be negative (default: -0.30)")
    parser.add_argument("--damo-start-layer", type=int, default=16,
                        help="DAMO: Layer to start applying correction (default: 16)")
    # ILD-specific arguments (only used when --decode ild)
    # Official hyperparameters (from latent_denoising_plan.md):
    #   critical_layers=[17, 18, 19, 20], denoise_steps=1 (ILD-1) or 3 (ILD-3),
    #   base_strength=0.7, momentum=0.9, noise_threshold=0.5
    parser.add_argument("--ild-critical-layers", type=int, nargs='+', default=[17, 18, 19, 20],
                        help="ILD: Layer indices (0-indexed) for denoising (default: [17, 18, 19, 20])")
    parser.add_argument("--ild-denoise-steps", type=int, default=1,
                        help="ILD: Number of denoising iterations - 1 (ILD-1) or 3 (ILD-3) (default: 1)")
    parser.add_argument("--ild-base-strength", type=float, default=0.7,
                        help="ILD: Base denoising strength in [0, 1] (default: 0.7)")
    parser.add_argument("--ild-momentum", type=float, default=0.9,
                        help="ILD: EMA momentum for trend estimation in [0, 1] (default: 0.9)")
    parser.add_argument("--ild-noise-threshold", type=float, default=0.5,
                        help="ILD: Minimum magnitude ratio for noise detection (default: 0.5)")
    # VCD-specific arguments (Official CVPR 2024 Highlight - Section 4.1)
    parser.add_argument("--vcd-alpha", type=float, default=1.0,
                        help="VCD: Contrastive decoding weight α (default: 1.0)")
    parser.add_argument("--vcd-beta", type=float, default=0.1,
                        help="VCD: Adaptive plausibility threshold β (default: 0.1)")
    parser.add_argument("--vcd-noise-step", type=int, default=999,
                        help="VCD: Diffusion noise steps (default: 999 for POPE, use 500 for CHAIR)")
    parser.add_argument("--vcd-gamma", type=float, default=0.1,
                        help="VCD: Noise level per step γ (default: 0.1)")
    # VCLS-specific arguments (Visual-Contrastive Latent Steering)
    # Lightweight + Efficient: Single forward pass, task-adaptive strength
    parser.add_argument("--vcls-strength", type=float, default=0.02,
                        help="VCLS: Base steering strength (default: 0.02 for MME)")
    parser.add_argument("--vcls-layers", type=str, default="18",
                        help="VCLS: Critical layer indices, comma-separated (default: 18)")
    parser.add_argument("--vcls-null-type", type=str, default="zero",
                        choices=["zero", "gaussian", "diffusion"],
                        help="VCLS: Null image type (default: zero)")
    parser.add_argument("--vcls-task-type", type=str, default="auto",
                        choices=["auto", "pope", "mme", "chair"],
                        help="VCLS: Task type for auto strength selection (default: auto)")
    parser.add_argument("--vcls-conditional", action="store_true", default=True,
                        help="VCLS: Only steer when drifting from visual (default: True)")
    parser.add_argument("--no-vcls-conditional", action="store_false", dest="vcls_conditional",
                        help="VCLS: Always steer (unconditional)")

    # FFN Weaken arguments (Layer 18 FFN weakening based on residual analysis)
    parser.add_argument("--ffn-weaken-layer", type=int, default=18,
                        help="FFN Weaken: Target layer for FFN weakening (default: 18)")
    parser.add_argument("--ffn-weaken-strength", type=float, default=0.5,
                        help="FFN Weaken: Weakening strength, 0.5 = reduce by 50%% (default: 0.5)")
    # SeeMe - Two-stage visual token selection (ICML 2026)
    parser.add_argument("--seeme-k", type=int, default=14,
                        help="SeeMe: Layer index for token selection (default: 14)")
    parser.add_argument("--seeme-retain-ratio", type=float, default=0.05,
                        help="SeeMe: Stage 1 retention ratio (default: 0.05)")
    parser.add_argument("--seeme-top-k", type=int, default=2,
                        help="SeeMe: Number of neighbors for token fusion (default: 2)")
    parser.add_argument("--seeme-select-n", type=int, default=54,
                        help="SeeMe: Stage 2 selection count (default: 54)")
    parser.add_argument("--seeme-attention-mode", type=str, default="text_image",
                        choices=["text_image", "cls", "last_token"],
                        help="SeeMe: Attention mode for selection (default: text_image)")
    # DCLA - Dynamic Cross-Layer Aggregation
    parser.add_argument("--dcla-tau", type=float, default=0.7,
                        help="DCLA: Cosine similarity threshold for correction (default: 0.7)")
    parser.add_argument("--dcla-alpha", type=float, default=0.89,
                        help="DCLA: Mixing weight for current layer (default: 0.89)")
    parser.add_argument("--dcla-aggregator-alpha", type=float, default=1.0,
                        help="DCLA: Exponential weight for soft aggregator (default: 1.0)")
    # SPIN - Selective Pruning of Image-attending Heads
    parser.add_argument("--spin-routed-head", type=float, default=0.8,
                        help="SPIN: Fraction of heads to activate (default: 0.8)")
    parser.add_argument("--spin-small-num-mask", type=float, default=0.1,
                        help="SPIN: Scaling factor for unselected heads (default: 0.1)")
    parser.add_argument("--spin-start-layer", type=int, default=0,
                        help="SPIN: First layer to apply SPIN (default: 0)")
    parser.add_argument("--spin-end-layer", type=int, default=32,
                        help="SPIN: Last layer to apply SPIN (default: 32)")
    # DoLa - Decoding by Contrasting Layers (ICLR 2024)
    # Official 7B settings: early_exit_layers = 0,2,4,6,8,10,12,14,32
    parser.add_argument("--dola-mature-layer", type=int, default=32,
                        help="DoLa: Mature layer index (default: 32 for 7B model)")
    parser.add_argument("--dola-premature-layer", type=int, default=None,
                        help="DoLa: Premature layer for static mode (default: None, use dynamic)")
    parser.add_argument("--dola-candidate-layers", type=str, default="0,2,4,6,8,10,12,14",
                        help="DoLa: Candidate premature layers for dynamic mode (default: 0,2,4,6,8,10,12,14)")
    parser.add_argument("--dola-relative-top", type=float, default=0.1,
                        help="DoLa: Relative top filter threshold (default: 0.1)")
    args = parser.parse_args()

    # Set default VTI data dir if not specified
    if args.vti_data_dir is None and args.image_folder:
        # Default to parent of image_folder (e.g., /path/to/coco)
        args.vti_data_dir = os.path.dirname(args.image_folder.rstrip('/'))

    eval_model(args)
