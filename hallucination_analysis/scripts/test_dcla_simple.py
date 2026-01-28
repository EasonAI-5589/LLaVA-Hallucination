#!/usr/bin/env python3
"""
简单测试DCLA的核心逻辑：
- 聚合历史层
- 计算余弦相似度
- 看是否会触发干预 (cos_sim < tau)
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
    """DCLA的聚合器"""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def __call__(self, previous_hidden_states):
        if len(previous_hidden_states) == 0:
            return None
        num_layers = len(previous_hidden_states)
        device = previous_hidden_states[0].device
        dtype = previous_hidden_states[0].dtype
        stacked = torch.stack(previous_hidden_states, dim=0)
        powers = torch.arange(num_layers, device=device, dtype=dtype)
        weights = torch.exp(self.alpha * (powers - powers.max()))
        weights = weights / weights.sum()
        weights = weights.view(-1, 1, 1, 1)
        aggregated = (stacked * weights).sum(dim=0)
        return aggregated


def analyze_sample(model, tokenizer, image_processor, sample, image_folder, tau=0.7):
    """分析单个样本，看DCLA会在哪些层触发"""

    image_path = os.path.join(image_folder, sample['image'])
    image = Image.open(image_path).convert('RGB')
    image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()

    question = sample['text']
    conv = conv_templates['llava_v1'].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + question)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

    aggregator = SoftWeightAggregator(alpha=1.0)
    previous_hidden = []
    layer_cos_sims = []
    triggered_layers = []

    def make_hook(layer_idx):
        def hook(module, input, output):
            nonlocal previous_hidden, layer_cos_sims, triggered_layers
            hidden_states = output[0] if isinstance(output, tuple) else output

            if len(previous_hidden) > 0:
                agg_hidden = aggregator(previous_hidden)
                # flatten整个序列
                h_current = hidden_states.reshape(hidden_states.size(0), -1)
                h_agg = agg_hidden.reshape(agg_hidden.size(0), -1)
                cos_sim = F.cosine_similarity(h_current, h_agg, dim=-1).mean().item()
                layer_cos_sims.append((layer_idx, cos_sim))

                if cos_sim < tau:
                    triggered_layers.append(layer_idx)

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
    gt = sample['label']

    return {
        'question_id': sample.get('question_id', 0),
        'gt_label': gt,
        'pred': pred,
        'correct': pred.lower() == gt.lower(),
        'layer_cos_sims': layer_cos_sims,
        'triggered_layers': triggered_layers,
        'num_triggered': len(triggered_layers),
    }


def main():
    print("=" * 70)
    print("测试DCLA核心逻辑：余弦相似度检测")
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

    # DCLA原始参数
    tau = 0.7  # DCLA的阈值

    print(f"\nDCLA参数: tau={tau}")

    results = []
    for sample in tqdm(sampled_data, desc="Analyzing"):
        result = analyze_sample(model, tokenizer, image_processor, sample, image_folder, tau=tau)
        results.append(result)

    # 统计
    print("\n" + "=" * 70)
    print("结果统计")
    print("=" * 70)

    # 分组
    correct_yes = [r for r in results if r['gt_label'].lower() == 'yes' and r['correct']]
    correct_no = [r for r in results if r['gt_label'].lower() == 'no' and r['correct']]
    omission = [r for r in results if r['gt_label'].lower() == 'yes' and not r['correct']]
    fabrication = [r for r in results if r['gt_label'].lower() == 'no' and not r['correct']]

    print(f"\n样本分布:")
    print(f"  正确Yes: {len(correct_yes)}")
    print(f"  正确No: {len(correct_no)}")
    print(f"  遗漏型: {len(omission)}")
    print(f"  虚构型: {len(fabrication)}")

    # 触发情况
    print(f"\n触发干预的样本数 (tau={tau}):")
    for name, group in [("正确Yes", correct_yes), ("正确No", correct_no),
                        ("遗漏型", omission), ("虚构型", fabrication)]:
        if not group:
            continue
        triggered = sum(1 for r in group if r['num_triggered'] > 0)
        avg_triggers = np.mean([r['num_triggered'] for r in group])
        print(f"  {name}: {triggered}/{len(group)} 触发, 平均触发层数={avg_triggers:.1f}")

    # 查看各层的余弦相似度分布
    print("\n" + "=" * 70)
    print("各层余弦相似度分布 (Layer 15-20)")
    print("=" * 70)

    for layer_idx in [15, 16, 17, 18, 19, 20]:
        print(f"\n--- Layer {layer_idx} ---")
        for name, group in [("正确Yes", correct_yes), ("正确No", correct_no),
                            ("遗漏型", omission), ("虚构型", fabrication)]:
            if not group:
                continue
            sims = []
            for r in group:
                for l, s in r['layer_cos_sims']:
                    if l == layer_idx:
                        sims.append(s)
            if sims:
                below_tau = sum(1 for s in sims if s < tau)
                print(f"  {name}: 平均={np.mean(sims):.4f}, 范围=[{min(sims):.4f}, {max(sims):.4f}], <{tau}: {below_tau}/{len(sims)}")

    # 测试不同阈值
    print("\n" + "=" * 70)
    print("不同阈值的触发情况")
    print("=" * 70)

    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]

    print(f"\n{'阈值':<10} {'正确Yes触发':<15} {'正确No触发':<15} {'遗漏型触发':<15} {'虚构型触发':<15}")
    print("-" * 70)

    for tau_test in thresholds:
        def count_triggered(group, tau_val):
            count = 0
            for r in group:
                for l, s in r['layer_cos_sims']:
                    if s < tau_val:
                        count += 1
                        break  # 只要有一层触发就算
            return count

        t_yes = count_triggered(correct_yes, tau_test)
        t_no = count_triggered(correct_no, tau_test)
        t_om = count_triggered(omission, tau_test)
        t_fab = count_triggered(fabrication, tau_test)

        print(f"{tau_test:<10} {t_yes}/{len(correct_yes):<12} {t_no}/{len(correct_no):<12} "
              f"{t_om}/{len(omission):<12} {t_fab}/{len(fabrication):<12}")

    print("\n结论: 如果所有类型的触发率都差不多，说明DCLA无法区分幻觉和正常样本")


if __name__ == "__main__":
    main()
