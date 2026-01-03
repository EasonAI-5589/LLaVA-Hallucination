#!/usr/bin/env python3
"""
追踪每一层softmax后，Yes/No token的概率如何变化
看答案的概率是如何在不同层"涌现"的
"""

import argparse
import torch
import torch.nn.functional as F
import os
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path

from PIL import Image


def get_yes_no_token_ids(tokenizer):
    """获取Yes/No相关token的ID"""
    # 尝试不同的变体
    yes_variants = ["Yes", "yes", "YES", " Yes", " yes"]
    no_variants = ["No", "no", "NO", " No", " no"]

    yes_ids = []
    no_ids = []

    for v in yes_variants:
        ids = tokenizer.encode(v, add_special_tokens=False)
        yes_ids.extend(ids)

    for v in no_variants:
        ids = tokenizer.encode(v, add_special_tokens=False)
        no_ids.extend(ids)

    yes_ids = list(set(yes_ids))
    no_ids = list(set(no_ids))

    print(f"Yes token IDs: {yes_ids}")
    print(f"No token IDs: {no_ids}")

    # 解码验证
    for tid in yes_ids[:3]:
        print(f"  {tid} -> '{tokenizer.decode([tid])}'")
    for tid in no_ids[:3]:
        print(f"  {tid} -> '{tokenizer.decode([tid])}'")

    return yes_ids, no_ids


def analyze_layer_probabilities(model, tokenizer, input_ids, image_tensor, image_sizes, yes_ids, no_ids):
    """
    分析每一层的Yes/No概率
    返回: layer_probs = [(yes_prob, no_prob, entropy, top1_token, top1_prob), ...]
    """
    model.eval()

    with torch.no_grad():
        # 准备输入
        inputs = input_ids.to(device='cuda', non_blocking=True)
        images = image_tensor.to(dtype=torch.float16, device='cuda', non_blocking=True)

        # 获取inputs_embeds
        (
            _,
            position_ids,
            attention_mask,
            _,
            inputs_embeds,
            _
        ) = model.prepare_inputs_labels_for_multimodal(
            inputs,
            None,  # position_ids
            None,  # attention_mask
            None,  # past_key_values
            None,  # labels
            images,
            image_sizes=image_sizes
        )

        # 手动前向传播，收集每层的hidden states
        hidden_states = inputs_embeds

        # 获取lm_head用于投影
        lm_head = model.lm_head

        layer_probs = []

        # Layer 0 (embedding layer)
        # LLaVA结构: model.model.norm
        norm_layer = model.model.norm
        logits = lm_head(norm_layer(hidden_states))  # 需要先norm
        probs = F.softmax(logits[:, -1, :].float(), dim=-1)  # 只看最后一个位置

        yes_prob = sum(probs[0, tid].item() for tid in yes_ids if tid < probs.shape[-1])
        no_prob = sum(probs[0, tid].item() for tid in no_ids if tid < probs.shape[-1])
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean().item()
        top1_prob, top1_idx = probs[0].max(dim=-1)
        top1_token = tokenizer.decode([top1_idx.item()])

        layer_probs.append({
            'layer': 0,
            'yes_prob': yes_prob,
            'no_prob': no_prob,
            'yes_no_ratio': yes_prob / (no_prob + 1e-10),
            'entropy': entropy,
            'top1_token': top1_token,
            'top1_prob': top1_prob.item()
        })

        # 通过每一层 (LLaVA结构: model.model.layers)
        for layer_idx, decoder_layer in enumerate(model.model.layers):
            # 需要构造attention_mask
            batch_size, seq_length = hidden_states.shape[:2]

            # 简化：不使用attention mask（对于单样本推理影响不大）
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=None,
                position_ids=None,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
            )

            hidden_states = layer_outputs[0]

            # 投影到vocabulary space
            # 注意：中间层也需要经过final norm才能有意义地投影
            normed_hidden = norm_layer(hidden_states)
            logits = lm_head(normed_hidden)
            probs = F.softmax(logits[:, -1, :].float(), dim=-1)

            yes_prob = sum(probs[0, tid].item() for tid in yes_ids if tid < probs.shape[-1])
            no_prob = sum(probs[0, tid].item() for tid in no_ids if tid < probs.shape[-1])
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean().item()
            top1_prob, top1_idx = probs[0].max(dim=-1)
            top1_token = tokenizer.decode([top1_idx.item()])

            layer_probs.append({
                'layer': layer_idx + 1,
                'yes_prob': yes_prob,
                'no_prob': no_prob,
                'yes_no_ratio': yes_prob / (no_prob + 1e-10),
                'entropy': entropy,
                'top1_token': top1_token,
                'top1_prob': top1_prob.item()
            })

    return layer_probs


def main(args):
    # 加载模型
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name
    )

    # 获取Yes/No token IDs
    yes_ids, no_ids = get_yes_no_token_ids(tokenizer)

    # 加载问题
    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]

    if args.num_samples > 0:
        import random
        random.seed(42)
        questions = random.sample(questions, min(args.num_samples, len(questions)))

    print(f"\nAnalyzing {len(questions)} samples...")

    # 存储所有样本的轨迹
    all_trajectories = []

    for line in tqdm(questions):
        image_file = line["image"]
        qs = line["text"]
        gt_label = line.get("label", "unknown")

        # 构造prompt
        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        # 加载图像
        image_path = os.path.join(args.image_folder, image_file)
        image = Image.open(image_path).convert('RGB')
        image_tensor = process_images([image], image_processor, model.config)
        if isinstance(image_tensor, list):
            image_tensor = image_tensor[0]
        # 确保有batch维度
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids = input_ids.unsqueeze(0)  # Add batch dimension

        # 分析每层概率
        layer_probs = analyze_layer_probabilities(
            model, tokenizer, input_ids, image_tensor, [image.size], yes_ids, no_ids
        )

        # 获取模型预测
        final_yes = layer_probs[-1]['yes_prob']
        final_no = layer_probs[-1]['no_prob']
        pred_label = "yes" if final_yes > final_no else "no"
        is_correct = (pred_label == gt_label)

        all_trajectories.append({
            'question_id': line.get('question_id', 0),
            'gt_label': gt_label,
            'pred_label': pred_label,
            'is_correct': is_correct,
            'layer_probs': layer_probs
        })

    # 保存结果
    output_file = args.output_file or 'token_prob_trajectories.json'
    with open(output_file, 'w') as f:
        json.dump(all_trajectories, f, indent=2)
    print(f"\nSaved trajectories to: {output_file}")

    # 可视化
    visualize_trajectories(all_trajectories, output_prefix=output_file.replace('.json', ''))

    # 统计
    correct_count = sum(1 for t in all_trajectories if t['is_correct'])
    print(f"\nAccuracy: {correct_count}/{len(all_trajectories)} = {100*correct_count/len(all_trajectories):.2f}%")


def visualize_trajectories(all_trajectories, output_prefix='token_prob'):
    """可视化概率轨迹"""

    # 分离正确和错误样本
    correct_trajs = [t for t in all_trajectories if t['is_correct']]
    halluc_trajs = [t for t in all_trajectories if not t['is_correct']]

    print(f"\nCorrect: {len(correct_trajs)}, Hallucination: {len(halluc_trajs)}")

    num_layers = len(all_trajectories[0]['layer_probs'])
    layers = list(range(num_layers))

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. Yes概率轨迹
    ax1 = axes[0, 0]

    # 提取数据
    def extract_metric(trajs, metric):
        return np.array([[lp[metric] for lp in t['layer_probs']] for t in trajs])

    if len(correct_trajs) > 0:
        correct_yes = extract_metric(correct_trajs, 'yes_prob')
        ax1.plot(layers, correct_yes.mean(axis=0), 'g-', linewidth=2, label='Correct', marker='o', markersize=3)
        ax1.fill_between(layers,
                         correct_yes.mean(axis=0) - correct_yes.std(axis=0),
                         correct_yes.mean(axis=0) + correct_yes.std(axis=0),
                         color='green', alpha=0.2)

    if len(halluc_trajs) > 0:
        halluc_yes = extract_metric(halluc_trajs, 'yes_prob')
        ax1.plot(layers, halluc_yes.mean(axis=0), 'r-', linewidth=2, label='Hallucination', marker='s', markersize=3)
        ax1.fill_between(layers,
                         halluc_yes.mean(axis=0) - halluc_yes.std(axis=0),
                         halluc_yes.mean(axis=0) + halluc_yes.std(axis=0),
                         color='red', alpha=0.2)

    ax1.set_xlabel('Layer')
    ax1.set_ylabel('P(Yes)')
    ax1.set_title('Yes Probability Across Layers')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. No概率轨迹
    ax2 = axes[0, 1]

    if len(correct_trajs) > 0:
        correct_no = extract_metric(correct_trajs, 'no_prob')
        ax2.plot(layers, correct_no.mean(axis=0), 'g-', linewidth=2, label='Correct', marker='o', markersize=3)
        ax2.fill_between(layers,
                         correct_no.mean(axis=0) - correct_no.std(axis=0),
                         correct_no.mean(axis=0) + correct_no.std(axis=0),
                         color='green', alpha=0.2)

    if len(halluc_trajs) > 0:
        halluc_no = extract_metric(halluc_trajs, 'no_prob')
        ax2.plot(layers, halluc_no.mean(axis=0), 'r-', linewidth=2, label='Hallucination', marker='s', markersize=3)
        ax2.fill_between(layers,
                         halluc_no.mean(axis=0) - halluc_no.std(axis=0),
                         halluc_no.mean(axis=0) + halluc_no.std(axis=0),
                         color='red', alpha=0.2)

    ax2.set_xlabel('Layer')
    ax2.set_ylabel('P(No)')
    ax2.set_title('No Probability Across Layers')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Yes/No比值
    ax3 = axes[0, 2]

    if len(correct_trajs) > 0:
        correct_ratio = extract_metric(correct_trajs, 'yes_no_ratio')
        # Clip extreme values for visualization
        correct_ratio = np.clip(correct_ratio, 0, 10)
        ax3.plot(layers, correct_ratio.mean(axis=0), 'g-', linewidth=2, label='Correct', marker='o', markersize=3)

    if len(halluc_trajs) > 0:
        halluc_ratio = extract_metric(halluc_trajs, 'yes_no_ratio')
        halluc_ratio = np.clip(halluc_ratio, 0, 10)
        ax3.plot(layers, halluc_ratio.mean(axis=0), 'r-', linewidth=2, label='Hallucination', marker='s', markersize=3)

    ax3.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, label='Equal')
    ax3.set_xlabel('Layer')
    ax3.set_ylabel('P(Yes) / P(No)')
    ax3.set_title('Yes/No Probability Ratio')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Entropy轨迹
    ax4 = axes[1, 0]

    if len(correct_trajs) > 0:
        correct_ent = extract_metric(correct_trajs, 'entropy')
        ax4.plot(layers, correct_ent.mean(axis=0), 'g-', linewidth=2, label='Correct', marker='o', markersize=3)

    if len(halluc_trajs) > 0:
        halluc_ent = extract_metric(halluc_trajs, 'entropy')
        ax4.plot(layers, halluc_ent.mean(axis=0), 'r-', linewidth=2, label='Hallucination', marker='s', markersize=3)

    ax4.set_xlabel('Layer')
    ax4.set_ylabel('Entropy')
    ax4.set_title('Prediction Entropy Across Layers')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Top1概率轨迹
    ax5 = axes[1, 1]

    if len(correct_trajs) > 0:
        correct_top1 = extract_metric(correct_trajs, 'top1_prob')
        ax5.plot(layers, correct_top1.mean(axis=0), 'g-', linewidth=2, label='Correct', marker='o', markersize=3)

    if len(halluc_trajs) > 0:
        halluc_top1 = extract_metric(halluc_trajs, 'top1_prob')
        ax5.plot(layers, halluc_top1.mean(axis=0), 'r-', linewidth=2, label='Hallucination', marker='s', markersize=3)

    ax5.set_xlabel('Layer')
    ax5.set_ylabel('Top-1 Probability')
    ax5.set_title('Top-1 Token Probability (Confidence)')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. 按GT label分组的Yes概率
    ax6 = axes[1, 2]

    # 分成4组：正确预测yes, 正确预测no, 错误预测yes, 错误预测no
    gt_yes_correct = [t for t in all_trajectories if t['gt_label'] == 'yes' and t['is_correct']]
    gt_no_correct = [t for t in all_trajectories if t['gt_label'] == 'no' and t['is_correct']]
    gt_yes_wrong = [t for t in all_trajectories if t['gt_label'] == 'yes' and not t['is_correct']]
    gt_no_wrong = [t for t in all_trajectories if t['gt_label'] == 'no' and not t['is_correct']]

    if len(gt_yes_correct) > 0:
        data = extract_metric(gt_yes_correct, 'yes_prob')
        ax6.plot(layers, data.mean(axis=0), 'g-', linewidth=2, label=f'GT=Yes, Pred=Yes ({len(gt_yes_correct)})', marker='o', markersize=3)

    if len(gt_no_correct) > 0:
        data = extract_metric(gt_no_correct, 'yes_prob')
        ax6.plot(layers, data.mean(axis=0), 'b-', linewidth=2, label=f'GT=No, Pred=No ({len(gt_no_correct)})', marker='^', markersize=3)

    if len(gt_yes_wrong) > 0:
        data = extract_metric(gt_yes_wrong, 'yes_prob')
        ax6.plot(layers, data.mean(axis=0), 'r--', linewidth=2, label=f'GT=Yes, Pred=No ({len(gt_yes_wrong)})', marker='x', markersize=5)

    if len(gt_no_wrong) > 0:
        data = extract_metric(gt_no_wrong, 'yes_prob')
        ax6.plot(layers, data.mean(axis=0), 'm--', linewidth=2, label=f'GT=No, Pred=Yes ({len(gt_no_wrong)})', marker='s', markersize=3)

    ax6.set_xlabel('Layer')
    ax6.set_ylabel('P(Yes)')
    ax6.set_title('Yes Probability by GT Label & Correctness')
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_prefix}_visualization.png', dpi=300, bbox_inches='tight')
    print(f"Saved visualization to: {output_prefix}_visualization.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--output-file", type=str, default="token_prob_trajectories.json")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-samples", type=int, default=50)
    args = parser.parse_args()

    main(args)
