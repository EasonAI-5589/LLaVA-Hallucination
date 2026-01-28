#!/usr/bin/env python3
"""
测试DCLA方法本身能否区分幻觉和正常样本
直接用DCLA的modeling_llama_dcla跑一遍，对比原始模型
"""

import os
import sys
import json
import torch
import numpy as np
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, '/mnt/world_foundational_model/kai/LLaVA-Hallucination')

from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from PIL import Image


def load_original_model():
    """加载原始模型"""
    from llava.model.builder import load_pretrained_model
    model_path = "/mnt/kai_ckp/model/llava-v1.5-7b"
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, None, model_name
    )
    model.eval()
    return tokenizer, model, image_processor


def evaluate_model(model, tokenizer, image_processor, data, image_folder, desc="Evaluating"):
    """评估模型"""
    results = []

    for sample in tqdm(data, desc=desc):
        image_path = os.path.join(image_folder, sample['image'])
        image = Image.open(image_path).convert('RGB')
        image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()

        question = sample['text']
        conv = conv_templates['llava_v1'].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        with torch.no_grad():
            outputs = model(input_ids, images=image_tensor, return_dict=True)

        pred = tokenizer.decode([outputs.logits[0, -1, :].argmax().item()]).strip()
        gt = sample['label']

        results.append({
            'question_id': sample.get('question_id', 0),
            'gt_label': gt,
            'pred': pred,
            'correct': pred.lower() == gt.lower(),
        })

    return results


def main():
    print("=" * 70)
    print("测试DCLA方法效果")
    print("=" * 70)

    # 加载数据
    pope_file = "/mnt/kai_ckp/datasets/eval/pope/coco/coco_pope_adversarial.json"
    image_folder = "/mnt/kai_ckp/datasets/eval/pope/val2014"

    with open(pope_file, 'r') as f:
        data = [json.loads(line) for line in f]

    import random
    random.seed(42)
    sampled_data = random.sample(data, min(50, len(data)))

    # ========== 测试原始模型 ==========
    print("\n加载原始模型...")
    tokenizer, model_original, image_processor = load_original_model()

    print("\n评估原始模型...")
    results_original = evaluate_model(model_original, tokenizer, image_processor, sampled_data, image_folder, "Original")

    # 统计
    correct_original = sum(1 for r in results_original if r['correct'])
    print(f"\n原始模型准确率: {correct_original}/{len(results_original)} ({correct_original/len(results_original)*100:.1f}%)")

    # 分类
    gt_yes = [r for r in results_original if r['gt_label'].lower() == 'yes']
    gt_no = [r for r in results_original if r['gt_label'].lower() == 'no']

    yes_correct = sum(1 for r in gt_yes if r['correct'])
    no_correct = sum(1 for r in gt_no if r['correct'])

    print(f"  GT=Yes准确率: {yes_correct}/{len(gt_yes)} ({yes_correct/len(gt_yes)*100:.1f}%)")
    print(f"  GT=No准确率: {no_correct}/{len(gt_no)} ({no_correct/len(gt_no)*100:.1f}%)")

    # 清理
    del model_original
    torch.cuda.empty_cache()

    # ========== 测试DCLA模型 ==========
    print("\n" + "=" * 70)
    print("加载DCLA模型...")

    # 替换modeling_llama为DCLA版本
    import transformers.models.llama.modeling_llama as original_llama

    # 保存原始模块
    original_module = sys.modules.get('transformers.models.llama.modeling_llama')

    # 加载DCLA版本
    import importlib.util
    dcla_path = '/mnt/world_foundational_model/kai/LLaVA-Hallucination/hallucination_analysis/scripts/modeling_llama_dcla'
    spec = importlib.util.spec_from_file_location("modeling_llama_dcla", dcla_path)
    dcla_module = importlib.util.module_from_spec(spec)

    # 需要先设置正确的包路径
    dcla_module.__package__ = 'transformers.models.llama'

    try:
        spec.loader.exec_module(dcla_module)

        # 替换
        sys.modules['transformers.models.llama.modeling_llama'] = dcla_module

        # 重新加载LLaVA模型
        from llava.model.builder import load_pretrained_model

        model_path = "/mnt/kai_ckp/model/llava-v1.5-7b"
        model_name = get_model_name_from_path(model_path)
        tokenizer, model_dcla, image_processor, context_len = load_pretrained_model(
            model_path, None, model_name
        )
        model_dcla.eval()

        print("\n评估DCLA模型...")
        results_dcla = evaluate_model(model_dcla, tokenizer, image_processor, sampled_data, image_folder, "DCLA")

        # 统计
        correct_dcla = sum(1 for r in results_dcla if r['correct'])
        print(f"\nDCLA模型准确率: {correct_dcla}/{len(results_dcla)} ({correct_dcla/len(results_dcla)*100:.1f}%)")

        gt_yes_dcla = [r for r in results_dcla if r['gt_label'].lower() == 'yes']
        gt_no_dcla = [r for r in results_dcla if r['gt_label'].lower() == 'no']

        yes_correct_dcla = sum(1 for r in gt_yes_dcla if r['correct'])
        no_correct_dcla = sum(1 for r in gt_no_dcla if r['correct'])

        print(f"  GT=Yes准确率: {yes_correct_dcla}/{len(gt_yes_dcla)} ({yes_correct_dcla/len(gt_yes_dcla)*100:.1f}%)")
        print(f"  GT=No准确率: {no_correct_dcla}/{len(gt_no_dcla)} ({no_correct_dcla/len(gt_no_dcla)*100:.1f}%)")

        # 对比
        print("\n" + "=" * 70)
        print("对比")
        print("=" * 70)

        # 找出变化的样本
        changed = []
        for r_orig, r_dcla in zip(results_original, results_dcla):
            if r_orig['pred'] != r_dcla['pred']:
                changed.append({
                    'qid': r_orig['question_id'],
                    'gt': r_orig['gt_label'],
                    'orig_pred': r_orig['pred'],
                    'dcla_pred': r_dcla['pred'],
                    'orig_correct': r_orig['correct'],
                    'dcla_correct': r_dcla['correct'],
                })

        print(f"\n预测发生变化的样本: {len(changed)}/{len(results_original)}")

        if changed:
            fixed = [c for c in changed if not c['orig_correct'] and c['dcla_correct']]
            broken = [c for c in changed if c['orig_correct'] and not c['dcla_correct']]

            print(f"  修复的样本(错→对): {len(fixed)}")
            print(f"  破坏的样本(对→错): {len(broken)}")

            if fixed:
                print("\n修复的样本:")
                for c in fixed:
                    print(f"  QID {c['qid']}: GT={c['gt']}, {c['orig_pred']}→{c['dcla_pred']}")

            if broken:
                print("\n破坏的样本:")
                for c in broken:
                    print(f"  QID {c['qid']}: GT={c['gt']}, {c['orig_pred']}→{c['dcla_pred']}")

    except Exception as e:
        print(f"加载DCLA模型失败: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 恢复原始模块
        if original_module:
            sys.modules['transformers.models.llama.modeling_llama'] = original_module


if __name__ == "__main__":
    main()
