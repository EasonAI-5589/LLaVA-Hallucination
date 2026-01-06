"""
InstructBLIP POPE evaluation script with decoding method support.

Supports:
- Greedy/Beam search (baseline)
- PAI (ECCV 2024)
- VISTA (ICML 2025)
- VCD (CVPR 2024)

Usage:
    # Greedy baseline
    python -m instructblip.evaluate.model_vqa_pope \
        --model-type vicuna7b \
        --question-file /path/to/pope_questions.jsonl \
        --image-folder /path/to/images \
        --answers-file /path/to/answers.jsonl

    # PAI
    python -m instructblip.evaluate.model_vqa_pope \
        --model-type vicuna7b \
        --decode pai \
        --pai-alpha 0.2 --pai-gamma 1.1 \
        ...

    # VISTA
    python -m instructblip.evaluate.model_vqa_pope \
        --model-type vicuna7b \
        --decode vista \
        --vsv --vsv-lambda 0.01 \
        --sla --sla-alpha 0.3 \
        ...

    # VCD
    python -m instructblip.evaluate.model_vqa_pope \
        --model-type vicuna7b \
        --decode vcd \
        --vcd-alpha 1.0 --vcd-beta 0.1 --vcd-noise-step 999 \
        ...
"""
import argparse
import torch
import os
import json
from tqdm import tqdm

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from instructblip.model.builder import load_instructblip_model


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    import math
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


class POPEDataset(Dataset):
    """Dataset for POPE evaluation."""

    def __init__(self, questions, image_folder, vis_processor):
        self.questions = questions
        self.image_folder = image_folder
        self.vis_processor = vis_processor

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        question = line["text"]

        # Load and process image
        image_path = os.path.join(self.image_folder, image_file)
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.vis_processor(image)

        return {
            "image": image_tensor,
            "question": question,
            "question_id": line.get("question_id", index),
            "image_file": image_file,
        }

    def __len__(self):
        return len(self.questions)


def collate_fn(batch):
    images = torch.stack([item["image"] for item in batch], dim=0)
    questions = [item["question"] for item in batch]
    question_ids = [item["question_id"] for item in batch]
    image_files = [item["image_file"] for item in batch]
    return {
        "images": images,
        "questions": questions,
        "question_ids": question_ids,
        "image_files": image_files,
    }


def create_data_loader(questions, image_folder, vis_processor, batch_size=1, num_workers=4):
    dataset = POPEDataset(questions, image_folder, vis_processor)
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=collate_fn,
    )
    return data_loader


def eval_model(args):
    """Run POPE evaluation on InstructBLIP model."""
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

    # Load questions
    with open(args.question_file, "r") as f:
        questions = [json.loads(line) for line in f]

    # Handle chunking for distributed evaluation
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

    # Create data loader
    data_loader = create_data_loader(
        questions,
        args.image_folder,
        vis_processor,
        batch_size=1,
        num_workers=args.num_workers,
    )

    # Create output directory
    os.makedirs(os.path.dirname(args.answers_file), exist_ok=True)

    # Run evaluation
    ans_file = open(args.answers_file, "w")

    for batch in tqdm(data_loader, desc="Evaluating"):
        images = batch["images"].to(model.device)
        questions_text = batch["questions"]
        question_ids = batch["question_ids"]
        image_files = batch["image_files"]

        # Create prompt for POPE (yes/no question)
        prompts = [q + " Answer the question using a single word or phrase." for q in questions_text]

        # Create samples dict for InstructBLIP
        samples = {
            "image": images,
            "prompt": prompts,
        }

        # Generate answers based on decode method
        with torch.no_grad():
            if decode_method == "greedy":
                outputs = model.generate(
                    samples,
                    use_nucleus_sampling=args.use_nucleus_sampling,
                    num_beams=args.num_beams,
                    max_length=args.max_new_tokens,
                    min_length=1,
                    top_p=args.top_p,
                    temperature=args.temperature,
                )

            elif decode_method == "pai":
                outputs = generate_with_pai(model, samples, args)

            elif decode_method == "vista":
                outputs = generate_with_vista(model, samples, args)

            elif decode_method == "vcd":
                outputs = generate_with_vcd(model, samples, args)

            elif decode_method == "damo":
                outputs = generate_with_damo(model, samples, args)

            elif decode_method == "ffn_weaken":
                outputs = generate_with_ffn_weaken(model, samples, args)

            else:
                raise ValueError(f"Unknown decode method: {decode_method}")

        # Process outputs
        for i, output in enumerate(outputs):
            ans_id = question_ids[i]
            answer = output.strip()

            ans_file.write(json.dumps({
                "question_id": ans_id,
                "prompt": prompts[i],
                "text": answer,
                "answer_id": ans_id,
                "model_id": f"instructblip-{args.model_type}-{decode_method}",
                "metadata": {"decode_method": decode_method},
            }) + "\n")
            ans_file.flush()

    ans_file.close()
    print(f"Saved answers to {args.answers_file}")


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

    # InstructBLIP generates with inputs_embeds, so we need a custom generate
    # For PAI, we modify the attention and then call standard generate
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
            min_length=1,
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
    - VSV: Visual Steering Vector, injects visual information into MLP layers
    - SLA: Self-Logits Augmentation, mixes early layer logits with final layer

    Note: SLA is implemented via forward hook that modifies logits during generation.
    This matches the official VISTA implementation for InstructBLIP.

    Reference: https://github.com/LzVv123456/VISTA
    """
    from instructblip.decode import VISTAConfig, apply_vista_decode_instructblip

    # Build VISTA config (per-sample VSV computation, official approach)
    vista_config = VISTAConfig(
        use_vsv=args.vsv,
        vsv_lambda=args.vsv_lambda,
        vsv_layers=args.vsv_layers,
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
            min_length=1,
        )

        # Cleanup VISTA
        cleanup_fn()

    outputs[outputs == 0] = 2
    output_text = model.llm_tokenizer.batch_decode(outputs, skip_special_tokens=True)
    output_text = [text.strip() for text in output_text]

    return output_text


def generate_with_vcd(model, samples, args):
    """
    Generate with VCD decode method.

    Note: Official VCD uses nucleus sampling (do_sample=True, top_p=1.0), but we use
    greedy decoding (do_sample=False) by default for POPE evaluation consistency.
    This is more appropriate for yes/no questions and matches other methods.

    Reference: https://github.com/DAMO-NLP-SG/VCD
    """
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
            min_length=1,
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
    - Accumulates activation momentum across layers to maintain decoding consistency
    - Detects hallucination surges via early exit distribution analysis
    - Applies momentum correction when cosine similarity drops below threshold

    Official hyperparameters (Table 6 - LLaVA POPE):
        alpha=0.7, beta1=0.20, beta2=0.40, tau=-0.30

    Reference: https://github.com/tunantu/DAMO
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

    image = samples["image"]
    prompt = samples["prompt"]
    bs = image.size(0)

    # Apply DAMO hooks
    cleanup_fn = apply_damo_decode_instructblip(model, damo_config)

    # Generate using standard InstructBLIP generate
    # DAMO hooks will automatically apply momentum correction
    try:
        outputs = model.generate(
            samples,
            use_nucleus_sampling=args.use_nucleus_sampling,
            num_beams=args.num_beams,
            max_length=args.max_new_tokens,
            min_length=1,
            top_p=args.top_p,
            temperature=args.temperature,
        )
    finally:
        # Always cleanup hooks
        cleanup_fn()

    return outputs


def generate_with_ffn_weaken(model, samples, args):
    """
    Generate with FFN Weaken decode method.

    FFN Weaken - Weakens FFN output at a specific layer to reduce hallucination.
    Based on residual analysis findings that FFN over-correction causes hallucinations.

    Key findings from LLaVA ablation:
        - POPE: optimal at Layer=18, Strength=0.6-0.7
        - MME: optimal at Layer=17, Strength=0.01-0.02
    """
    from instructblip.decode import FFNWeakenConfig, apply_ffn_weaken_instructblip

    # Build FFN Weaken config
    ffn_config = FFNWeakenConfig(
        target_layer=args.ffn_weaken_layer,
        strength=args.ffn_weaken_strength,
    )

    print(f"[FFN-Weaken] Config: layer={ffn_config.target_layer}, strength={ffn_config.strength}")

    # Apply FFN weakening
    cleanup_fn = apply_ffn_weaken_instructblip(model, ffn_config)

    # Generate using standard InstructBLIP generate
    try:
        outputs = model.generate(
            samples,
            use_nucleus_sampling=args.use_nucleus_sampling,
            num_beams=args.num_beams,
            max_length=args.max_new_tokens,
            min_length=1,
            top_p=args.top_p,
            temperature=args.temperature,
        )
    finally:
        # Always cleanup
        cleanup_fn()

    return outputs


def eval_model_batch(args, question_files, answers_files):
    """Run POPE evaluation on multiple files with single model load."""
    # Load model ONCE
    print(f"Loading InstructBLIP {args.model_type}...")
    model, vis_processor = load_instructblip_model(
        model_type=args.model_type,
        llm_model=args.llm_model,
        device="cuda" if torch.cuda.is_available() else "cpu",
        precision=args.precision,
    )

    decode_method = args.decode.lower() if args.decode else "greedy"
    print(f"[INFO] Using decode method: {decode_method}")
    print(f"[INFO] Processing {len(question_files)} files with single model load")

    # Process each file
    for idx, q_file in enumerate(question_files):
        a_file = answers_files[idx] if answers_files else q_file.replace(".json", "_answers.jsonl")
        print(f"\n[{idx+1}/{len(question_files)}] Processing: {os.path.basename(q_file)}")

        # Load questions
        with open(q_file, "r") as f:
            questions = [json.loads(line) for line in f]

        # Handle chunking
        questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

        # Create data loader
        data_loader = create_data_loader(
            questions,
            args.image_folder,
            vis_processor,
            batch_size=1,
            num_workers=args.num_workers,
        )

        # Create output directory
        os.makedirs(os.path.dirname(a_file), exist_ok=True)

        # Run evaluation (reuse the generation logic from eval_model)
        ans_file = open(a_file, "w")

        for batch in tqdm(data_loader, desc="Evaluating"):
            images = batch["images"].to(model.device)
            questions_text = batch["questions"]
            question_ids = batch["question_ids"]
            image_files = batch["image_files"]

            prompts = [q + " Answer the question using a single word or phrase." for q in questions_text]
            samples = {"image": images, "prompt": prompts}

            with torch.no_grad():
                if decode_method == "greedy":
                    outputs = model.generate(
                        samples,
                        use_nucleus_sampling=args.use_nucleus_sampling,
                        num_beams=args.num_beams,
                        max_length=args.max_new_tokens,
                        min_length=1,
                        top_p=args.top_p,
                        temperature=args.temperature,
                    )
                elif decode_method == "ffn_weaken":
                    outputs = generate_with_ffn_weaken(model, samples, args)
                else:
                    outputs = model.generate(
                        samples,
                        use_nucleus_sampling=args.use_nucleus_sampling,
                        num_beams=args.num_beams,
                        max_length=args.max_new_tokens,
                        min_length=1,
                        top_p=args.top_p,
                        temperature=args.temperature,
                    )

            for qid, img_file, output in zip(question_ids, image_files, outputs):
                ans_file.write(json.dumps({
                    "question_id": qid,
                    "image": img_file,
                    "text": output,
                }) + "\n")

        ans_file.close()
        print(f"Saved answers to {a_file}")

    print(f"\n[INFO] Batch processing complete! Processed {len(question_files)} files.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", type=str, default="vicuna7b",
                        choices=["vicuna7b", "vicuna13b"])
    parser.add_argument("--llm-model", type=str, default=None,
                        help="Path to LLM model (optional)")
    parser.add_argument("--question-file", type=str, default=None,
                        help="Single question file (legacy)")
    parser.add_argument("--question-files", type=str, default=None,
                        help="Comma-separated question files for batch processing")
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--answers-file", type=str, default=None,
                        help="Single answers file (legacy)")
    parser.add_argument("--answers-files", type=str, default=None,
                        help="Comma-separated answers files for batch processing")
    parser.add_argument("--precision", type=str, default="fp16",
                        choices=["fp16", "fp32"])
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)

    # Generation parameters
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--use-nucleus-sampling", action="store_true")

    # Decode method
    parser.add_argument("--decode", type=str, default="greedy",
                        choices=["greedy", "pai", "vista", "vcd", "damo", "ffn_weaken"],
                        help="Decoding method to use")

    # PAI parameters
    parser.add_argument("--pai-alpha", type=float, default=0.2,
                        help="PAI attention amplification (0.2 for resampler)")
    parser.add_argument("--pai-gamma", type=float, default=1.1,
                        help="PAI CFG guidance scale")
    parser.add_argument("--pai-cfg", action="store_true", default=True,
                        help="Enable PAI CFG")

    # VISTA parameters (per-sample VSV, official approach)
    parser.add_argument("--vsv", action="store_true",
                        help="Enable VSV (Visual Steering Vector)")
    parser.add_argument("--vsv-lambda", type=float, default=0.01,
                        help="VSV lambda (0.01 for POPE, 0.17 for CHAIR)")
    parser.add_argument("--vsv-layers", type=str, default=None,
                        help="VSV target layers (e.g., '2,32')")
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
    parser.add_argument("--vcd-noise-step", type=int, default=999,
                        help="VCD noise steps (999 for POPE, 500 for others)")

    # DAMO parameters (ICLR 2025)
    parser.add_argument("--damo-alpha", type=float, default=0.7,
                        help="DAMO momentum decay (official: 0.7)")
    parser.add_argument("--damo-beta1", type=float, default=0.20,
                        help="DAMO normal momentum weight (LLaVA POPE: 0.20)")
    parser.add_argument("--damo-beta2", type=float, default=0.40,
                        help="DAMO hallucination-triggered weight (LLaVA POPE: 0.40)")
    parser.add_argument("--damo-tau", type=float, default=-0.30,
                        help="DAMO cosine similarity threshold (official: -0.30)")
    parser.add_argument("--damo-start-layer", type=int, default=16,
                        help="DAMO start layer for monitoring (official: 16)")

    # FFN Weaken parameters
    parser.add_argument("--ffn-weaken-layer", type=int, default=18,
                        help="FFN weaken target layer (default: 18)")
    parser.add_argument("--ffn-weaken-strength", type=float, default=0.5,
                        help="FFN weaken strength (0.5 = 50%% reduction)")

    args = parser.parse_args()

    # Handle batch processing mode
    if args.question_files:
        q_files = args.question_files.split(",")
        a_files = args.answers_files.split(",") if args.answers_files else None
        if a_files and len(q_files) != len(a_files):
            raise ValueError("Number of question files must match answer files")
        eval_model_batch(args, q_files, a_files)
    else:
        # Legacy single file mode
        if not args.question_file or not args.answers_file:
            raise ValueError("Either --question-files or --question-file/--answers-file required")
        eval_model(args)


if __name__ == "__main__":
    main()
