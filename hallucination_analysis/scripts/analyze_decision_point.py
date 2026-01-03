#!/usr/bin/env python3
"""
分析幻觉样本在哪一层做出错误决策
找到正确答案概率被错误答案概率超过的"决策点"
"""

import json
import numpy as np
import matplotlib.pyplot as plt

def load_trajectories(json_path):
    with open(json_path, 'r') as f:
        return json.load(f)

def find_decision_point(layer_probs, gt_label):
    """
    找到决策翻转点：正确答案的概率被错误答案概率超过的那一层

    Returns:
        decision_layer: 做出最终决策的层
        flip_layer: 概率翻转的层（如果有的话）
        trajectory: (correct_prob, wrong_prob) 轨迹
    """
    correct_probs = []
    wrong_probs = []

    for lp in layer_probs:
        if gt_label == 'yes':
            correct_probs.append(lp['yes_prob'])
            wrong_probs.append(lp['no_prob'])
        else:
            correct_probs.append(lp['no_prob'])
            wrong_probs.append(lp['yes_prob'])

    correct_probs = np.array(correct_probs)
    wrong_probs = np.array(wrong_probs)

    # 找到wrong > correct的第一个层
    wrong_wins = wrong_probs > correct_probs

    flip_layer = None
    if wrong_wins.any():
        flip_layer = np.where(wrong_wins)[0][0]

    # 最终决策层（概率差异最大的层，通常是最后几层）
    diff = wrong_probs - correct_probs
    decision_layer = len(layer_probs) - 1  # 默认最后一层

    return decision_layer, flip_layer, correct_probs, wrong_probs


def analyze_hallucinations(trajectories):
    """分析所有幻觉样本"""

    halluc_samples = [t for t in trajectories if not t['is_correct']]
    correct_samples = [t for t in trajectories if t['is_correct']]

    print(f"总样本: {len(trajectories)}")
    print(f"正确: {len(correct_samples)}, 幻觉: {len(halluc_samples)}")
    print()

    # 分析每个幻觉样本
    halluc_analysis = []

    print("=" * 80)
    print("幻觉样本详细分析")
    print("=" * 80)

    for i, sample in enumerate(halluc_samples):
        gt = sample['gt_label']
        pred = sample['pred_label']
        qid = sample['question_id']

        decision_layer, flip_layer, correct_probs, wrong_probs = find_decision_point(
            sample['layer_probs'], gt
        )

        # 找关键层：正确答案概率最高的层 vs 最终层
        best_correct_layer = np.argmax(correct_probs)
        best_correct_prob = correct_probs[best_correct_layer]
        final_correct_prob = correct_probs[-1]
        final_wrong_prob = wrong_probs[-1]

        print(f"\n样本 {i+1} (QID: {qid})")
        print(f"  GT: {gt}, Pred: {pred}")
        print(f"  翻转层 (wrong > correct): Layer {flip_layer}")
        print(f"  正确答案概率最高: Layer {best_correct_layer} (P={best_correct_prob:.4f})")
        print(f"  最终层: P(correct)={final_correct_prob:.4f}, P(wrong)={final_wrong_prob:.4f}")

        # 检查是否"曾经知道正确答案"
        if best_correct_prob > 0.3 and final_correct_prob < best_correct_prob * 0.5:
            print(f"  ⚠️ 模型曾经'知道'正确答案，但后来改变了！")

        halluc_analysis.append({
            'qid': qid,
            'gt': gt,
            'pred': pred,
            'flip_layer': flip_layer,
            'best_correct_layer': best_correct_layer,
            'best_correct_prob': best_correct_prob,
            'final_correct_prob': final_correct_prob,
            'final_wrong_prob': final_wrong_prob,
            'correct_probs': correct_probs,
            'wrong_probs': wrong_probs
        })

    return halluc_analysis, correct_samples


def visualize_hallucination_decisions(halluc_analysis, output_path='hallucination_decision_analysis.png'):
    """可视化幻觉样本的决策过程"""

    n_samples = len(halluc_analysis)
    if n_samples == 0:
        print("No hallucination samples to visualize")
        return

    # 创建子图：每个幻觉样本一个
    cols = min(4, n_samples)
    rows = (n_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    if n_samples == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if rows > 1 or cols > 1 else [axes]

    for i, (ax, h) in enumerate(zip(axes, halluc_analysis)):
        layers = np.arange(len(h['correct_probs']))

        ax.plot(layers, h['correct_probs'], 'g-', linewidth=2,
                label=f'P(GT={h["gt"]})', marker='o', markersize=3)
        ax.plot(layers, h['wrong_probs'], 'r-', linewidth=2,
                label=f'P(Pred={h["pred"]})', marker='s', markersize=3)

        # 标记翻转点
        if h['flip_layer'] is not None:
            ax.axvline(x=h['flip_layer'], color='orange', linestyle='--',
                      linewidth=2, label=f'Flip @ L{h["flip_layer"]}')

        # 标记最高正确概率点
        ax.scatter([h['best_correct_layer']], [h['best_correct_prob']],
                   c='blue', s=100, zorder=5, marker='*',
                   label=f'Best correct @ L{h["best_correct_layer"]}')

        ax.set_xlabel('Layer')
        ax.set_ylabel('Probability')
        ax.set_title(f'QID {h["qid"]}: GT={h["gt"]}, Pred={h["pred"]}')
        ax.legend(fontsize=7, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.05, 1.05)

    # 隐藏多余的子图
    for j in range(len(halluc_analysis), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved to: {output_path}")


def visualize_flip_statistics(halluc_analysis, correct_samples, output_path='flip_statistics.png'):
    """统计翻转层的分布"""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. 翻转层分布
    ax1 = axes[0, 0]
    flip_layers = [h['flip_layer'] for h in halluc_analysis if h['flip_layer'] is not None]
    if flip_layers:
        ax1.hist(flip_layers, bins=range(0, 35), alpha=0.7, color='red', edgecolor='black')
        ax1.set_xlabel('Layer')
        ax1.set_ylabel('Count')
        ax1.set_title('Hallucination: Layer where wrong answer overtakes correct')
        ax1.axvline(x=np.mean(flip_layers), color='blue', linestyle='--',
                   label=f'Mean: {np.mean(flip_layers):.1f}')
        ax1.legend()

    # 2. 最佳正确概率层分布
    ax2 = axes[0, 1]
    best_layers = [h['best_correct_layer'] for h in halluc_analysis]
    ax2.hist(best_layers, bins=range(0, 35), alpha=0.7, color='green', edgecolor='black')
    ax2.set_xlabel('Layer')
    ax2.set_ylabel('Count')
    ax2.set_title('Hallucination: Layer with highest correct answer probability')
    if best_layers:
        ax2.axvline(x=np.mean(best_layers), color='blue', linestyle='--',
                   label=f'Mean: {np.mean(best_layers):.1f}')
        ax2.legend()

    # 3. 正确vs幻觉样本的"概率下降"对比
    ax3 = axes[1, 0]

    # 幻觉样本：计算正确答案概率的最大值和最终值的差
    halluc_drops = []
    for h in halluc_analysis:
        drop = h['best_correct_prob'] - h['final_correct_prob']
        halluc_drops.append(drop)

    # 正确样本：同样计算
    correct_drops = []
    for sample in correct_samples:
        gt = sample['gt_label']
        if gt == 'yes':
            probs = [lp['yes_prob'] for lp in sample['layer_probs']]
        else:
            probs = [lp['no_prob'] for lp in sample['layer_probs']]
        probs = np.array(probs)
        drop = np.max(probs) - probs[-1]
        correct_drops.append(drop)

    ax3.boxplot([correct_drops, halluc_drops], labels=['Correct', 'Hallucination'])
    ax3.set_ylabel('Probability Drop (max - final)')
    ax3.set_title('Correct Answer Probability Drop\n(Higher = model "forgot" correct answer)')
    ax3.grid(True, alpha=0.3)

    # 4. 每个幻觉样本的轨迹概览
    ax4 = axes[1, 1]
    for h in halluc_analysis:
        layers = np.arange(len(h['correct_probs']))
        ax4.plot(layers, h['correct_probs'], 'g-', alpha=0.5, linewidth=1)
        ax4.plot(layers, h['wrong_probs'], 'r-', alpha=0.5, linewidth=1)

    ax4.set_xlabel('Layer')
    ax4.set_ylabel('Probability')
    ax4.set_title('All Hallucination Trajectories\n(Green=Correct ans, Red=Wrong ans)')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved to: {output_path}")


def main():
    trajectories = load_trajectories('token_prob_trajectories.json')

    halluc_analysis, correct_samples = analyze_hallucinations(trajectories)

    print("\n" + "=" * 80)
    print("统计摘要")
    print("=" * 80)

    flip_layers = [h['flip_layer'] for h in halluc_analysis if h['flip_layer'] is not None]
    best_layers = [h['best_correct_layer'] for h in halluc_analysis]

    print(f"\n翻转层统计 (wrong > correct):")
    if flip_layers:
        print(f"  平均: Layer {np.mean(flip_layers):.1f}")
        print(f"  最早: Layer {min(flip_layers)}")
        print(f"  最晚: Layer {max(flip_layers)}")

    print(f"\n正确答案概率最高的层:")
    print(f"  平均: Layer {np.mean(best_layers):.1f}")
    print(f"  范围: Layer {min(best_layers)} - {max(best_layers)}")

    # 检查是否有"知道答案但后来改变"的情况
    forgot_count = sum(1 for h in halluc_analysis
                       if h['best_correct_prob'] > 0.3 and
                       h['final_correct_prob'] < h['best_correct_prob'] * 0.5)
    print(f"\n'曾知道答案但后来改变'的样本: {forgot_count}/{len(halluc_analysis)}")

    # 可视化
    visualize_hallucination_decisions(halluc_analysis)
    visualize_flip_statistics(halluc_analysis, correct_samples)


if __name__ == "__main__":
    main()
