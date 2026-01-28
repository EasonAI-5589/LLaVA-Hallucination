#!/usr/bin/env python3
"""
直接测试DCLA方法能否提高准确率
通过替换transformers的modeling_llama来实现
"""

import os
import sys
import json
import torch
import shutil
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, '/mnt/world_foundational_model/kai/LLaVA-Hallucination')

from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from PIL import Image


def evaluate(model, tokenizer, image_processor, data, image_folder, desc="Eval"):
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
            'gt': gt,
            'pred': pred,
            'correct': pred.lower() == gt.lower(),
        })
    return results


def main():
    print("=" * 70)
    print("测试DCLA方法准确率")
    print("=" * 70)

    # 加载数据
    pope_file = "/mnt/kai_ckp/datasets/eval/pope/coco/coco_pope_adversarial.json"
    image_folder = "/mnt/kai_ckp/datasets/eval/pope/val2014"

    with open(pope_file, 'r') as f:
        data = [json.loads(line) for line in f]

    import random
    random.seed(42)
    sampled_data = random.sample(data, min(50, len(data)))

    # ========== 原始模型 ==========
    print("\n" + "=" * 70)
    print("原始模型")
    print("=" * 70)

    from llava.model.builder import load_pretrained_model
    model_path = "/mnt/kai_ckp/model/llava-v1.5-7b"
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(model_path, None, model_name)
    model.eval()

    results_original = evaluate(model, tokenizer, image_processor, sampled_data, image_folder, "Original")

    acc_orig = sum(1 for r in results_original if r['correct']) / len(results_original)
    print(f"\n原始模型准确率: {acc_orig*100:.1f}%")

    # 分类统计
    yes_samples = [r for r in results_original if r['gt'].lower() == 'yes']
    no_samples = [r for r in results_original if r['gt'].lower() == 'no']
    yes_acc = sum(1 for r in yes_samples if r['correct']) / len(yes_samples)
    no_acc = sum(1 for r in no_samples if r['correct']) / len(no_samples)
    print(f"  GT=Yes准确率: {yes_acc*100:.1f}% ({sum(1 for r in yes_samples if r['correct'])}/{len(yes_samples)})")
    print(f"  GT=No准确率: {no_acc*100:.1f}% ({sum(1 for r in no_samples if r['correct'])}/{len(no_samples)})")

    del model
    torch.cuda.empty_cache()

    # ========== DCLA模型 ==========
    print("\n" + "=" * 70)
    print("DCLA模型")
    print("=" * 70)

    # 备份原始modeling_llama.py
    transformers_path = '/mnt/world_foundational_model/kai/conda/envs/llava/lib/python3.10/site-packages/transformers/models/llama'
    original_file = os.path.join(transformers_path, 'modeling_llama.py')
    backup_file = os.path.join(transformers_path, 'modeling_llama_backup.py')
    dcla_file = '/mnt/world_foundational_model/kai/LLaVA-Hallucination/hallucination_analysis/scripts/modeling_llama_dcla'

    # 备份
    if not os.path.exists(backup_file):
        shutil.copy(original_file, backup_file)
        print(f"已备份原始文件到 {backup_file}")

    # 复制DCLA版本
    shutil.copy(dcla_file, original_file)
    print(f"已替换为DCLA版本")

    # 需要重新import
    import importlib
    import transformers.models.llama.modeling_llama
    importlib.reload(transformers.models.llama.modeling_llama)

    # 重新加载llava
    import llava.model.language_model.llava_llama
    importlib.reload(llava.model.language_model.llava_llama)

    from llava.model.builder import load_pretrained_model as load_dcla
    tokenizer_dcla, model_dcla, image_processor_dcla, _ = load_dcla(model_path, None, model_name)
    model_dcla.eval()

    print(f"\nDCLA参数: tau=0.7, alpha=0.89")

    results_dcla = evaluate(model_dcla, tokenizer_dcla, image_processor_dcla, sampled_data, image_folder, "DCLA")

    acc_dcla = sum(1 for r in results_dcla if r['correct']) / len(results_dcla)
    print(f"\nDCLA模型准确率: {acc_dcla*100:.1f}%")

    yes_samples_dcla = [r for r in results_dcla if r['gt'].lower() == 'yes']
    no_samples_dcla = [r for r in results_dcla if r['gt'].lower() == 'no']
    yes_acc_dcla = sum(1 for r in yes_samples_dcla if r['correct']) / len(yes_samples_dcla)
    no_acc_dcla = sum(1 for r in no_samples_dcla if r['correct']) / len(no_samples_dcla)
    print(f"  GT=Yes准确率: {yes_acc_dcla*100:.1f}% ({sum(1 for r in yes_samples_dcla if r['correct'])}/{len(yes_samples_dcla)})")
    print(f"  GT=No准确率: {no_acc_dcla*100:.1f}% ({sum(1 for r in no_samples_dcla if r['correct'])}/{len(no_samples_dcla)})")

    # 恢复原始文件
    shutil.copy(backup_file, original_file)
    print(f"\n已恢复原始modeling_llama.py")

    # ========== 对比 ==========
    print("\n" + "=" * 70)
    print("对比")
    print("=" * 70)

    print(f"\n{'指标':<20} {'原始':<15} {'DCLA':<15} {'变化':<15}")
    print("-" * 60)
    print(f"{'总准确率':<20} {acc_orig*100:.1f}%{'':<10} {acc_dcla*100:.1f}%{'':<10} {(acc_dcla-acc_orig)*100:+.1f}%")
    print(f"{'GT=Yes准确率':<20} {yes_acc*100:.1f}%{'':<10} {yes_acc_dcla*100:.1f}%{'':<10} {(yes_acc_dcla-yes_acc)*100:+.1f}%")
    print(f"{'GT=No准确率':<20} {no_acc*100:.1f}%{'':<10} {no_acc_dcla*100:.1f}%{'':<10} {(no_acc_dcla-no_acc)*100:+.1f}%")

    # 详细变化
    changed = []
    for r_orig, r_dcla in zip(results_original, results_dcla):
        if r_orig['pred'] != r_dcla['pred']:
            changed.append({
                'qid': r_orig['question_id'],
                'gt': r_orig['gt'],
                'orig': r_orig['pred'],
                'dcla': r_dcla['pred'],
                'orig_correct': r_orig['correct'],
                'dcla_correct': r_dcla['correct'],
            })

    print(f"\n预测变化的样本: {len(changed)}")

    if changed:
        fixed = [c for c in changed if not c['orig_correct'] and c['dcla_correct']]
        broken = [c for c in changed if c['orig_correct'] and not c['dcla_correct']]

        print(f"  修复(错→对): {len(fixed)}")
        print(f"  破坏(对→错): {len(broken)}")

        if fixed:
            print("\n修复的样本:")
            for c in fixed:
                print(f"  QID {c['qid']}: GT={c['gt']}, {c['orig']}→{c['dcla']}")

        if broken:
            print("\n破坏的样本:")
            for c in broken:
                print(f"  QID {c['qid']}: GT={c['gt']}, {c['orig']}→{c['dcla']}")


if __name__ == "__main__":
    main()
