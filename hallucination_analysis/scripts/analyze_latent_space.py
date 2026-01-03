#!/usr/bin/env python3
"""
从Latent Space角度分析幻觉现象：
1. Hidden states在不同层的变化
2. 不同层对"Yes"和"No"方向的投影
3. Residual stream的贡献分析
"""

import argparse
import torch
import torch.nn.functional as F
import os
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path

from PIL import Image


def get_yes_no_directions(model, tokenizer):
    """
    获取Yes和No在embedding space中的方向
    这些方向可以用来分析hidden states与答案的关系
    """
    # 获取token IDs
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    # 获取lm_head的权重 (unembedding matrix)
    # lm_head: [vocab_size, hidden_dim] 或其转置
    lm_head_weight = model.lm_head.weight.data.to('cuda').float()  # [vocab_size, hidden_dim]

    yes_direction = lm_head_weight[yes_id]  # [hidden_dim]
    no_direction = lm_head_weight[no_id]

    # 归一化
    yes_direction = yes_direction / yes_direction.norm()
    no_direction = no_direction / no_direction.norm()

    # Yes-No方向 (从No指向Yes)
    yes_no_direction = yes_direction - no_direction
    yes_no_direction = yes_no_direction / yes_no_direction.norm()

    print(f"Yes token ID: {yes_id}, No token ID: {no_id}")
    cos_sim = F.cosine_similarity(yes_direction.unsqueeze(0), no_direction.unsqueeze(0))
    print(f"Yes-No direction cosine similarity: {cos_sim.item():.4f}")

    return yes_direction, no_direction, yes_no_direction, yes_id, no_id


def analyze_hidden_states(model, tokenizer, input_ids, image_tensor, image_sizes,
                          yes_dir, no_dir, yes_no_dir):
    """
    分析每一层的hidden states:
    1. 在Yes/No方向上的投影
    2. Hidden states的变化（残差贡献）
    3. 与最终预测的关系
    """
    model.eval()

    with torch.no_grad():
        inputs = input_ids.to(device='cuda', non_blocking=True)
        images = image_tensor.to(dtype=torch.float16, device='cuda', non_blocking=True)

        # 准备输入
        (_, position_ids, attention_mask, _, inputs_embeds, _) = \
            model.prepare_inputs_labels_for_multimodal(
                inputs, None, None, None, None, images, image_sizes=image_sizes
            )

        hidden_states = inputs_embeds
        norm_layer = model.model.norm
        lm_head = model.lm_head

        # 存储每层的分析结果
        layer_analysis = []

        # 将方向移到与hidden_states相同的设备
        device = hidden_states.device
        yes_dir = yes_dir.to(device)
        no_dir = no_dir.to(device)
        yes_no_dir = yes_no_dir.to(device)

        prev_hidden = None

        for layer_idx in range(-1, len(model.model.layers)):
            if layer_idx >= 0:
                # 通过decoder layer
                layer_outputs = model.model.layers[layer_idx](
                    hidden_states,
                    attention_mask=None,
                    position_ids=None,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                )
                hidden_states = layer_outputs[0]

            # 取最后一个位置的hidden state
            h = hidden_states[:, -1, :].float().to(device)  # [1, hidden_dim]

            # 归一化后的hidden state (用于投影分析)
            h_normed = norm_layer(hidden_states)[:, -1, :].float().to(device)

            # 确保方向向量在正确的设备上
            yes_dir_local = yes_dir.to(h_normed.device)
            no_dir_local = no_dir.to(h_normed.device)
            yes_no_dir_local = yes_no_dir.to(h_normed.device)

            # 1. 在Yes/No方向上的投影
            proj_yes = (h_normed @ yes_dir_local).item()
            proj_no = (h_normed @ no_dir_local).item()
            proj_yes_no = (h_normed @ yes_no_dir_local).item()  # 正=偏向Yes, 负=偏向No

            # 2. Hidden state的范数
            h_norm = h.norm().item()

            # 3. 残差贡献 (与上一层的差异)
            if prev_hidden is not None:
                residual = h - prev_hidden.to(h.device)
                residual_norm = residual.norm().item()
                residual_proj_yes_no = (residual @ yes_no_dir_local).item()
            else:
                residual_norm = 0
                residual_proj_yes_no = 0

            # 4. 通过lm_head得到logits (需要转换dtype)
            logits = lm_head(h_normed.half())
            probs = F.softmax(logits.float(), dim=-1)

            layer_analysis.append({
                'layer': layer_idx + 1,  # 0 = embedding, 1-32 = layers
                'proj_yes': proj_yes,
                'proj_no': proj_no,
                'proj_yes_no': proj_yes_no,
                'h_norm': h_norm,
                'residual_norm': residual_norm,
                'residual_proj_yes_no': residual_proj_yes_no,
                'hidden_state': h.cpu().numpy(),  # 保存用于后续分析
            })

            prev_hidden = h.clone()

        return layer_analysis


def main(args):
    # 加载模型
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name
    )

    # 获取Yes/No方向
    yes_dir, no_dir, yes_no_dir, yes_id, no_id = get_yes_no_directions(model, tokenizer)

    # 加载问题
    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]

    if args.num_samples > 0:
        import random
        random.seed(42)
        questions = random.sample(questions, min(args.num_samples, len(questions)))

    print(f"\nAnalyzing {len(questions)} samples...")

    all_results = []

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
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids = input_ids.unsqueeze(0)

        # 分析hidden states
        layer_analysis = analyze_hidden_states(
            model, tokenizer, input_ids, image_tensor, [image.size],
            yes_dir, no_dir, yes_no_dir
        )

        # 获取最终预测
        final_proj = layer_analysis[-1]['proj_yes_no']
        pred_label = 'yes' if final_proj > 0 else 'no'
        is_correct = (pred_label == gt_label)

        all_results.append({
            'question_id': line.get('question_id', 0),
            'gt_label': gt_label,
            'pred_label': pred_label,
            'is_correct': is_correct,
            'layer_analysis': layer_analysis
        })

    # 可视化分析
    visualize_latent_analysis(all_results, yes_no_dir.cpu().numpy())

    # 保存结果
    # 移除hidden_state以减小文件大小
    for r in all_results:
        for la in r['layer_analysis']:
            del la['hidden_state']

    with open('latent_analysis_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to latent_analysis_results.json")


def visualize_latent_analysis(all_results, yes_no_dir):
    """可视化Latent Space分析结果"""

    correct = [r for r in all_results if r['is_correct']]
    halluc = [r for r in all_results if not r['is_correct']]

    print(f"\nCorrect: {len(correct)}, Hallucination: {len(halluc)}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    num_layers = len(all_results[0]['layer_analysis'])
    layers = list(range(num_layers))

    # 1. Yes-No方向投影轨迹
    ax1 = axes[0, 0]

    def extract_proj(results, key):
        return np.array([[la[key] for la in r['layer_analysis']] for r in results])

    if len(correct) > 0:
        correct_proj = extract_proj(correct, 'proj_yes_no')
        ax1.plot(layers, correct_proj.mean(axis=0), 'g-', linewidth=2, label='Correct', marker='o', markersize=3)
        ax1.fill_between(layers,
                        correct_proj.mean(axis=0) - correct_proj.std(axis=0),
                        correct_proj.mean(axis=0) + correct_proj.std(axis=0),
                        color='green', alpha=0.2)

    if len(halluc) > 0:
        halluc_proj = extract_proj(halluc, 'proj_yes_no')
        ax1.plot(layers, halluc_proj.mean(axis=0), 'r-', linewidth=2, label='Hallucination', marker='s', markersize=3)
        ax1.fill_between(layers,
                        halluc_proj.mean(axis=0) - halluc_proj.std(axis=0),
                        halluc_proj.mean(axis=0) + halluc_proj.std(axis=0),
                        color='red', alpha=0.2)

    ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Layer')
    ax1.set_ylabel('Projection on Yes-No Direction')
    ax1.set_title('Hidden State Projection: Yes(+) vs No(-)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 残差贡献 (每层对Yes-No方向的贡献)
    ax2 = axes[0, 1]

    if len(correct) > 0:
        correct_res = extract_proj(correct, 'residual_proj_yes_no')
        ax2.plot(layers, correct_res.mean(axis=0), 'g-', linewidth=2, label='Correct', marker='o', markersize=3)

    if len(halluc) > 0:
        halluc_res = extract_proj(halluc, 'residual_proj_yes_no')
        ax2.plot(layers, halluc_res.mean(axis=0), 'r-', linewidth=2, label='Hallucination', marker='s', markersize=3)

    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Layer')
    ax2.set_ylabel('Residual Contribution to Yes-No')
    ax2.set_title('Per-Layer Residual Contribution\n(+ pushes toward Yes, - pushes toward No)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. 按GT label分组的投影轨迹
    ax3 = axes[0, 2]

    gt_yes_correct = [r for r in all_results if r['gt_label'] == 'yes' and r['is_correct']]
    gt_no_correct = [r for r in all_results if r['gt_label'] == 'no' and r['is_correct']]
    gt_yes_wrong = [r for r in all_results if r['gt_label'] == 'yes' and not r['is_correct']]
    gt_no_wrong = [r for r in all_results if r['gt_label'] == 'no' and not r['is_correct']]

    if len(gt_yes_correct) > 0:
        data = extract_proj(gt_yes_correct, 'proj_yes_no')
        ax3.plot(layers, data.mean(axis=0), 'g-', linewidth=2, label=f'GT=Yes, Correct ({len(gt_yes_correct)})')

    if len(gt_no_correct) > 0:
        data = extract_proj(gt_no_correct, 'proj_yes_no')
        ax3.plot(layers, data.mean(axis=0), 'b-', linewidth=2, label=f'GT=No, Correct ({len(gt_no_correct)})')

    if len(gt_yes_wrong) > 0:
        data = extract_proj(gt_yes_wrong, 'proj_yes_no')
        ax3.plot(layers, data.mean(axis=0), 'r--', linewidth=2, label=f'GT=Yes, Wrong ({len(gt_yes_wrong)})')

    if len(gt_no_wrong) > 0:
        data = extract_proj(gt_no_wrong, 'proj_yes_no')
        ax3.plot(layers, data.mean(axis=0), 'm--', linewidth=2, label=f'GT=No, Wrong ({len(gt_no_wrong)})')

    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Layer')
    ax3.set_ylabel('Projection on Yes-No Direction')
    ax3.set_title('Projection by GT Label & Correctness')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 4. Hidden state范数
    ax4 = axes[1, 0]

    if len(correct) > 0:
        correct_norm = extract_proj(correct, 'h_norm')
        ax4.plot(layers, correct_norm.mean(axis=0), 'g-', linewidth=2, label='Correct')

    if len(halluc) > 0:
        halluc_norm = extract_proj(halluc, 'h_norm')
        ax4.plot(layers, halluc_norm.mean(axis=0), 'r-', linewidth=2, label='Hallucination')

    ax4.set_xlabel('Layer')
    ax4.set_ylabel('Hidden State Norm')
    ax4.set_title('Hidden State Magnitude Across Layers')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. 残差范数 (每层添加的信息量)
    ax5 = axes[1, 1]

    if len(correct) > 0:
        correct_res_norm = extract_proj(correct, 'residual_norm')
        ax5.plot(layers, correct_res_norm.mean(axis=0), 'g-', linewidth=2, label='Correct')

    if len(halluc) > 0:
        halluc_res_norm = extract_proj(halluc, 'residual_norm')
        ax5.plot(layers, halluc_res_norm.mean(axis=0), 'r-', linewidth=2, label='Hallucination')

    ax5.set_xlabel('Layer')
    ax5.set_ylabel('Residual Norm')
    ax5.set_title('Per-Layer Residual Magnitude\n(Information added by each layer)')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. 幻觉样本的详细投影轨迹
    ax6 = axes[1, 2]

    for r in halluc:
        proj = [la['proj_yes_no'] for la in r['layer_analysis']]
        color = 'purple' if r['gt_label'] == 'no' else 'orange'
        linestyle = '-' if r['gt_label'] == 'no' else '--'
        ax6.plot(layers, proj, color=color, alpha=0.7, linewidth=1.5, linestyle=linestyle)

    ax6.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=2)
    ax6.set_xlabel('Layer')
    ax6.set_ylabel('Projection on Yes-No Direction')
    ax6.set_title('Individual Hallucination Trajectories\n(Purple=GT:No→Pred:Yes, Orange=GT:Yes→Pred:No)')
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('latent_space_analysis.png', dpi=300, bbox_inches='tight')
    print(f"Saved visualization to: latent_space_analysis.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-samples", type=int, default=50)
    args = parser.parse_args()

    main(args)
