import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.decode import PAIConfig, apply_pai_decode
from llava.decode import VISTAConfig, obtain_vsv, add_vsv_layers, remove_vsv_layers, add_logits_flag, remove_logits_flag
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
    # PAI requires eager attention (not SDPA/Flash) to modify attention weights
    attn_impl = args.attn_implementation
    if attn_impl is None and args.decode == "pai":
        attn_impl = "eager"  # PAI requires eager attention
    if attn_impl:
        print(f"[INFO] Using {attn_impl} attention implementation")

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name,
        pruning_method=args.pruning_method,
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

    data_bar = tqdm(zip(data_loader, questions), total=len(questions))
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

        with torch.inference_mode():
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

            output_ids, visual_token_num = model.generate(
                input_ids,
                images=image_tensors,
                image_sizes=image_sizes,
                **generate_kwargs)
            if hasattr(model.model, 'visual_token_num'):
                visual_token_num = model.model.visual_token_num
            data_bar.set_postfix(vtn=f"{visual_token_num}")

        # Cleanup VISTA
        if vista_cleanup:
            remove_vsv_layers(model)
        if vista_config is not None and vista_config.use_sla:
            remove_logits_flag(model)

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
                        choices=["greedy", "sampling", "beam", "pai", "vista"],
                        help="Decoding strategy: greedy, sampling, beam, pai, or vista")
    # PAI-specific arguments (only used when --decode pai)
    parser.add_argument("--pai-use-attn", action="store_true", default=True,
                        help="PAI: Enable attention intervention")
    parser.add_argument("--pai-alpha", type=float, default=0.2,
                        help="PAI: Attention amplification coefficient")
    parser.add_argument("--pai-use-cfg", action="store_true", default=False,
                        help="PAI: Enable CFG logits refinement (doubles inference time)")
    parser.add_argument("--pai-gamma", type=float, default=2.0,
                        help="PAI: CFG guidance scale (gamma, official default=2.0)")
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
    args = parser.parse_args()

    eval_model(args)
