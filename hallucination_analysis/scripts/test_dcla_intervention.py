#!/usr/bin/env python3
"""
测试DCLA思路：用历史层聚合的余弦相似度检测并干预Layer 18 FFN
"""

import os
import sys
import json
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, '/mnt/world_foundational_model/kai/LLaVA-Hallucination')

from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from PIL import Image


class SoftWeightAggregator:
    """指数加权聚合历史层"""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def __call__(self, previous_hidden_states):
        if len(previous_hidden_states) == 0:
            return None

        num_layers = len(previous_hidden_states)
        device = previous_hidden_states[0].device
        dtype = previous_hidden_states[0].dtype

        # [L, B, T, D]
        stacked = torch.stack(previous_hidden_states, dim=0)

        # 指数加权 [L]
        powers = torch.arange(num_layers, device=device, dtype=dtype)
        weights = torch.exp(self.alpha * (powers - powers.max()))
        weights = weights / weights.sum()
        weights = weights.view(-1, 1, 1, 1)

        # 加权聚合 → [B, T, D]
        aggregated = (stacked * weights).sum(dim=0)
        return aggregated


def analyze_sample_with_intervention(model, tokenizer, image_processor, sample, image_folder,
                                      intervention_layer=18, cos_threshold=0.7, ffn_scale=0.5):
    """分析单个样本，带干预"""

    image_path = os.path.join(image_folder, sample['image'])
    image = Image.open(image_path).convert('RGB')
    image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()

    question = sample['text']
    conv = conv_templates['llava_v1'].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + question)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

    # ========== 原始推理（不干预） ==========
    with torch.no_grad():
        outputs_original = model(
            input_ids,
            images=image_tensor,
            output_hidden_states=True,
            return_dict=True
        )

    original_logits = outputs_original.logits[0, -1, :]
    original_pred = tokenizer.decode([original_logits.argmax().item()]).strip()

    # ========== 干预推理 ==========
    # 收集每层的hidden states并在特定层干预
    aggregator = SoftWeightAggregator(alpha=1.0)

    norm = model.model.norm
    lm_head = model.lm_head

    # 手动逐层前向传播
    hidden_states_list = []

    # 获取输入embeddings
    if hasattr(model.model, 'embed_tokens'):
        inputs_embeds = model.model.embed_tokens(input_ids)
    else:
        inputs_embeds = model.get_input_embeddings()(input_ids)

    # 处理图像
    # 需要通过model的prepare_inputs_labels_for_multimodal来处理
    # 简化：直接用hook来干预

    # 使用hook进行干预
    previous_hidden = []
    intervention_triggered = False
    cos_sim_at_layer = None

    def make_layer_hook(layer_idx):
        def hook(module, input, output):
            nonlocal intervention_triggered, cos_sim_at_layer, previous_hidden

            hidden_states = output[0] if isinstance(output, tuple) else output

            if layer_idx == intervention_layer and len(previous_hidden) > 0:
                # 计算与历史聚合的余弦相似度
                agg_hidden = aggregator(previous_hidden)

                # 只看最后一个token
                h_current = hidden_states[:, -1, :].flatten()
                h_agg = agg_hidden[:, -1, :].flatten()

                cos_sim = F.cosine_similarity(h_current.unsqueeze(0), h_agg.unsqueeze(0)).item()
                cos_sim_at_layer = cos_sim

                if cos_sim < cos_threshold:
                    intervention_triggered = True
                    # 混合：用历史信息修正
                    alpha = ffn_scale
                    new_hidden = alpha * hidden_states + (1 - alpha) * agg_hidden

                    if isinstance(output, tuple):
                        return (new_hidden,) + output[1:]
                    else:
                        return new_hidden

            previous_hidden.append(hidden_states.detach())
            return output
        return hook

    # 注册hooks
    hooks = []
    for idx, layer in enumerate(model.model.layers):
        h = layer.register_forward_hook(make_layer_hook(idx))
        hooks.append(h)

    with torch.no_grad():
        outputs_intervened = model(
            input_ids,
            images=image_tensor,
            output_hidden_states=True,
            return_dict=True
        )

    # 移除hooks
    for h in hooks:
        h.remove()

    intervened_logits = outputs_intervened.logits[0, -1, :]
    intervened_pred = tokenizer.decode([intervened_logits.argmax().item()]).strip()

    return {
        'question_id': sample.get('question_id', 0),
        'gt_label': sample['label'],
        'original_pred': original_pred,
        'original_correct': original_pred.lower() == sample['label'].lower(),
        'intervened_pred': intervened_pred,
        'intervened_correct': intervened_pred.lower() == sample['label'].lower(),
        'intervention_triggered': intervention_triggered,
        'cos_sim_at_layer': cos_sim_at_layer,
    }


def main():
    print("=" * 70)
    print("测试DCLA思路：余弦相似度检测 + Layer干预")
    print("=" * 70)

    # 加载模型
    model_path = "/mnt/kai_ckp/model/llava-v1.5-7b"
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, None, model_name
    )
    model.eval()

    # 加载数据
    pope_file = "/mnt/kai_ckp/datasets/eval/pope/coco/coco_pope_adversarial.json"
    image_folder = "/mnt/kai_ckp/datasets/eval/pope/val2014"

    with open(pope_file, 'r') as f:
        data = [json.loads(line) for line in f]

    import random
    random.seed(42)
    sampled_data = random.sample(data, min(50, len(data)))

    # 首先分析余弦相似度分布
    print("\n" + "=" * 70)
    print("第一步：分析Layer 18的余弦相似度分布（不干预）")
    print("=" * 70)

    aggregator = SoftWeightAggregator(alpha=1.0)

    cos_sims_by_type = {
        'correct_yes': [],
        'correct_no': [],
        'omission': [],  # GT=Yes, Pred=No
        'fabrication': [],  # GT=No, Pred=Yes
    }

    for sample in tqdm(sampled_data, desc="Analyzing cosine similarity"):
        image_path = os.path.join(image_folder, sample['image'])
        image = Image.open(image_path).convert('RGB')
        image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()

        question = sample['text']
        conv = conv_templates['llava_v1'].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        previous_hidden = []
        cos_sim_layer18 = None

        def make_hook(layer_idx):
            def hook(module, input, output):
                nonlocal cos_sim_layer18, previous_hidden
                hidden_states = output[0] if isinstance(output, tuple) else output

                if layer_idx == 18 and len(previous_hidden) > 0:
                    agg_hidden = aggregator(previous_hidden)
                    h_current = hidden_states[:, -1, :].flatten()
                    h_agg = agg_hidden[:, -1, :].flatten()
                    cos_sim_layer18 = F.cosine_similarity(h_current.unsqueeze(0), h_agg.unsqueeze(0)).item()

                previous_hidden.append(hidden_states.detach())
            return hook

        hooks = []
        for idx, layer in enumerate(model.model.layers):
            h = layer.register_forward_hook(make_hook(idx))
            hooks.append(h)

        with torch.no_grad():
            outputs = model(input_ids, images=image_tensor, return_dict=True)

        for h in hooks:
            h.remove()

        pred = tokenizer.decode([outputs.logits[0, -1, :].argmax().item()]).strip()
        gt = sample['label'].lower()
        pred_lower = pred.lower()

        if gt == 'yes' and pred_lower == 'yes':
            cos_sims_by_type['correct_yes'].append(cos_sim_layer18)
        elif gt == 'no' and pred_lower == 'no':
            cos_sims_by_type['correct_no'].append(cos_sim_layer18)
        elif gt == 'yes' and pred_lower == 'no':
            cos_sims_by_type['omission'].append(cos_sim_layer18)
        elif gt == 'no' and pred_lower == 'yes':
            cos_sims_by_type['fabrication'].append(cos_sim_layer18)

    print("\nLayer 18 余弦相似度分布:")
    for type_name, sims in cos_sims_by_type.items():
        if sims:
            print(f"  {type_name}: n={len(sims)}, 平均={np.mean(sims):.4f}, 范围=[{min(sims):.4f}, {max(sims):.4f}]")

    # 测试不同阈值
    print("\n" + "=" * 70)
    print("第二步：测试不同阈值的干预效果")
    print("=" * 70)

    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    ffn_scales = [0.5, 0.7, 0.8]

    best_result = None
    best_score = -1

    for threshold in thresholds:
        for ffn_scale in ffn_scales:
            results = []
            for sample in sampled_data:
                result = analyze_sample_with_intervention(
                    model, tokenizer, image_processor, sample, image_folder,
                    intervention_layer=18, cos_threshold=threshold, ffn_scale=ffn_scale
                )
                results.append(result)

            # 统计
            original_correct = sum(1 for r in results if r['original_correct'])
            intervened_correct = sum(1 for r in results if r['intervened_correct'])
            interventions = sum(1 for r in results if r['intervention_triggered'])

            # 分类统计
            omission_fixed = 0
            omission_total = 0
            correct_broken = 0
            correct_total = 0

            for r in results:
                gt = r['gt_label'].lower()
                orig_correct = r['original_correct']
                new_correct = r['intervened_correct']

                if gt == 'yes' and not orig_correct:  # 遗漏型
                    omission_total += 1
                    if new_correct:
                        omission_fixed += 1
                elif orig_correct:  # 原本正确
                    correct_total += 1
                    if not new_correct:
                        correct_broken += 1

            # 评分：修复遗漏 - 破坏正确
            score = omission_fixed - correct_broken

            if score > best_score:
                best_score = score
                best_result = {
                    'threshold': threshold,
                    'ffn_scale': ffn_scale,
                    'original_acc': original_correct / len(results),
                    'intervened_acc': intervened_correct / len(results),
                    'interventions': interventions,
                    'omission_fixed': omission_fixed,
                    'omission_total': omission_total,
                    'correct_broken': correct_broken,
                    'correct_total': correct_total,
                }

            print(f"阈值={threshold}, ffn_scale={ffn_scale}: "
                  f"原始正确={original_correct}, 干预后正确={intervened_correct}, "
                  f"触发干预={interventions}, 修复遗漏={omission_fixed}/{omission_total}, "
                  f"破坏正确={correct_broken}/{correct_total}")

    print("\n" + "=" * 70)
    print("最优参数")
    print("=" * 70)
    print(f"阈值: {best_result['threshold']}")
    print(f"FFN缩放: {best_result['ffn_scale']}")
    print(f"原始准确率: {best_result['original_acc']*100:.1f}%")
    print(f"干预后准确率: {best_result['intervened_acc']*100:.1f}%")
    print(f"触发干预次数: {best_result['interventions']}")
    print(f"修复遗漏: {best_result['omission_fixed']}/{best_result['omission_total']}")
    print(f"破坏正确: {best_result['correct_broken']}/{best_result['correct_total']}")


if __name__ == "__main__":
    main()
