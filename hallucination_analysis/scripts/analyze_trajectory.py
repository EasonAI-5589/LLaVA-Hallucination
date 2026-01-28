#!/usr/bin/env python3
"""
将32层的指标回归成轨迹，分析正确样本和幻觉样本的轨迹差异
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy import stats
from scipy.interpolate import UnivariateSpline
import json
import sys

def load_data(kl_csv_path, mapping_json_path, use_logits=False):
    """加载数据并构建每个样本的32层轨迹"""

    if use_logits:
        # Logits KL format
        df = pd.read_csv(kl_csv_path, header=None,
                        names=['step', 'layer', 'kl_mean', 'kl_std', 'kl_max', 'entropy_mean', 'confidence_mean'])
        value_col = 'kl_mean'
    else:
        # Gaussian KL format
        df = pd.read_csv(kl_csv_path, header=None,
                        names=['step', 'layer', 'mu_mean', 'var_mean', 'mu_norm', 'var_log_mean', 'kl'])
        value_col = 'kl'

    # 转换数值列
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()
    df['step'] = df['step'].astype(int)
    df['layer'] = df['layer'].astype(int)

    # 加载mapping
    with open(mapping_json_path, 'r') as f:
        mappings = json.load(f)

    # 构建step -> is_correct的映射
    step_to_correct = {m['kl_step']: m['is_correct'] for m in mappings if m['kl_step'] is not None}

    return df, step_to_correct, value_col


def build_trajectories(df, step_to_correct, value_col, num_layers=32):
    """
    为每个样本构建32层的轨迹向量
    返回: trajectories [N, 32], labels [N]
    """
    trajectories = []
    labels = []
    steps = []

    for step in sorted(df['step'].unique()):
        if step not in step_to_correct:
            continue

        step_data = df[df['step'] == step].sort_values('layer')

        if len(step_data) < num_layers:
            continue

        # 提取32层的值作为轨迹
        trajectory = step_data[value_col].values[:num_layers]
        trajectories.append(trajectory)
        labels.append(1 if step_to_correct[step] else 0)  # 1=correct, 0=hallucination
        steps.append(step)

    return np.array(trajectories), np.array(labels), steps


def extract_trajectory_features(trajectories):
    """
    从轨迹中提取特征
    """
    features = {}

    # 1. 基础统计
    features['mean'] = np.mean(trajectories, axis=1)
    features['std'] = np.std(trajectories, axis=1)
    features['max'] = np.max(trajectories, axis=1)
    features['min'] = np.min(trajectories, axis=1)
    features['range'] = features['max'] - features['min']

    # 2. 轨迹形状特征
    # 一阶差分（变化率）
    diff1 = np.diff(trajectories, axis=1)
    features['diff_mean'] = np.mean(diff1, axis=1)
    features['diff_std'] = np.std(diff1, axis=1)
    features['diff_max'] = np.max(diff1, axis=1)

    # 二阶差分（加速度/曲率）
    diff2 = np.diff(diff1, axis=1)
    features['diff2_mean'] = np.mean(diff2, axis=1)
    features['diff2_std'] = np.std(diff2, axis=1)

    # 3. 分段特征（浅层 vs 深层）
    shallow = trajectories[:, :10]  # layer 1-10
    middle = trajectories[:, 10:22]  # layer 11-22
    deep = trajectories[:, 22:]  # layer 23-32

    features['shallow_mean'] = np.mean(shallow, axis=1)
    features['middle_mean'] = np.mean(middle, axis=1)
    features['deep_mean'] = np.mean(deep, axis=1)

    # 浅层-深层差异（类似DoLa的思想）
    features['deep_shallow_diff'] = features['deep_mean'] - features['shallow_mean']
    features['deep_middle_diff'] = features['deep_mean'] - features['middle_mean']

    # 4. 曲线拟合参数（多项式）
    x = np.arange(trajectories.shape[1])
    poly_coeffs = []
    for traj in trajectories:
        coeffs = np.polyfit(x, traj, deg=3)  # 三次多项式
        poly_coeffs.append(coeffs)
    poly_coeffs = np.array(poly_coeffs)

    features['poly_a'] = poly_coeffs[:, 0]  # 三次项系数
    features['poly_b'] = poly_coeffs[:, 1]  # 二次项系数
    features['poly_c'] = poly_coeffs[:, 2]  # 一次项系数
    features['poly_d'] = poly_coeffs[:, 3]  # 常数项

    # 5. 峰值位置
    features['argmax'] = np.argmax(trajectories, axis=1)
    features['argmin'] = np.argmin(trajectories, axis=1)

    # 6. 累积和的特征
    cumsum = np.cumsum(trajectories, axis=1)
    features['cumsum_final'] = cumsum[:, -1]
    features['cumsum_half'] = cumsum[:, 15]  # 中间点的累积

    return features


def analyze_features(features, labels):
    """分析每个特征在正确/幻觉样本之间的差异"""
    print("\n" + "="*80)
    print("轨迹特征统计分析")
    print("="*80)

    results = []

    print(f"\n{'Feature':<25} {'Correct':>15} {'Halluc':>15} {'Diff':>12} {'p-value':>12} {'Sig':>5}")
    print("-" * 85)

    for name, values in features.items():
        correct_vals = values[labels == 1]
        halluc_vals = values[labels == 0]

        mean_c = np.mean(correct_vals)
        mean_h = np.mean(halluc_vals)
        diff = mean_h - mean_c

        # t检验
        if len(correct_vals) > 1 and len(halluc_vals) > 1:
            t_stat, p_value = stats.ttest_ind(correct_vals, halluc_vals)
        else:
            p_value = 1.0

        sig = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""

        print(f"{name:<25} {mean_c:>15.4f} {mean_h:>15.4f} {diff:>12.4f} {p_value:>12.4e} {sig:>5}")

        results.append({
            'feature': name,
            'correct_mean': mean_c,
            'halluc_mean': mean_h,
            'diff': diff,
            'p_value': p_value
        })

    return pd.DataFrame(results)


def visualize_trajectories(trajectories, labels, output_prefix='trajectory'):
    """可视化轨迹"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    correct_traj = trajectories[labels == 1]
    halluc_traj = trajectories[labels == 0]

    # 1. 平均轨迹对比
    ax1 = axes[0, 0]
    layers = np.arange(1, trajectories.shape[1] + 1)

    correct_mean = np.mean(correct_traj, axis=0)
    correct_std = np.std(correct_traj, axis=0)
    halluc_mean = np.mean(halluc_traj, axis=0)
    halluc_std = np.std(halluc_traj, axis=0)

    ax1.plot(layers, correct_mean, 'g-', linewidth=2, label='Correct (mean)')
    ax1.fill_between(layers, correct_mean - correct_std, correct_mean + correct_std,
                     color='green', alpha=0.2)
    ax1.plot(layers, halluc_mean, 'r-', linewidth=2, label='Hallucination (mean)')
    ax1.fill_between(layers, halluc_mean - halluc_std, halluc_mean + halluc_std,
                     color='red', alpha=0.2)
    ax1.set_xlabel('Layer')
    ax1.set_ylabel('KL Divergence')
    ax1.set_title('Average Trajectory ± Std')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 所有轨迹
    ax2 = axes[0, 1]
    for traj in correct_traj:
        ax2.plot(layers, traj, 'g-', alpha=0.3, linewidth=0.5)
    for traj in halluc_traj:
        ax2.plot(layers, traj, 'r-', alpha=0.5, linewidth=0.8)
    ax2.set_xlabel('Layer')
    ax2.set_ylabel('KL Divergence')
    ax2.set_title(f'All Trajectories (Green={len(correct_traj)} correct, Red={len(halluc_traj)} halluc)')
    ax2.grid(True, alpha=0.3)

    # 3. 轨迹差分（变化率）
    ax3 = axes[0, 2]
    correct_diff = np.mean(np.diff(correct_traj, axis=1), axis=0)
    halluc_diff = np.mean(np.diff(halluc_traj, axis=1), axis=0)

    ax3.plot(layers[1:], correct_diff, 'g-', linewidth=2, marker='o', label='Correct')
    ax3.plot(layers[1:], halluc_diff, 'r-', linewidth=2, marker='s', label='Hallucination')
    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Layer')
    ax3.set_ylabel('ΔKL (layer i - layer i-1)')
    ax3.set_title('Trajectory Derivative (Change Rate)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. PCA降维
    ax4 = axes[1, 0]
    scaler = StandardScaler()
    traj_scaled = scaler.fit_transform(trajectories)

    pca = PCA(n_components=2)
    traj_pca = pca.fit_transform(traj_scaled)

    ax4.scatter(traj_pca[labels == 1, 0], traj_pca[labels == 1, 1],
                c='green', alpha=0.7, label='Correct', s=50)
    ax4.scatter(traj_pca[labels == 0, 0], traj_pca[labels == 0, 1],
                c='red', alpha=0.7, label='Hallucination', s=80, marker='x')
    ax4.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax4.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax4.set_title('PCA of Trajectories')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. 累积轨迹
    ax5 = axes[1, 1]
    correct_cumsum = np.mean(np.cumsum(correct_traj, axis=1), axis=0)
    halluc_cumsum = np.mean(np.cumsum(halluc_traj, axis=1), axis=0)

    ax5.plot(layers, correct_cumsum, 'g-', linewidth=2, label='Correct')
    ax5.plot(layers, halluc_cumsum, 'r-', linewidth=2, label='Hallucination')
    ax5.set_xlabel('Layer')
    ax5.set_ylabel('Cumulative KL')
    ax5.set_title('Cumulative Trajectory')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. 归一化轨迹（消除scale差异，只看形状）
    ax6 = axes[1, 2]
    # Min-max归一化每条轨迹
    def normalize_trajectory(traj):
        min_val = traj.min()
        max_val = traj.max()
        if max_val - min_val > 1e-8:
            return (traj - min_val) / (max_val - min_val)
        return traj - min_val

    correct_norm = np.array([normalize_trajectory(t) for t in correct_traj])
    halluc_norm = np.array([normalize_trajectory(t) for t in halluc_traj])

    ax6.plot(layers, np.mean(correct_norm, axis=0), 'g-', linewidth=2, label='Correct')
    ax6.plot(layers, np.mean(halluc_norm, axis=0), 'r-', linewidth=2, label='Hallucination')
    ax6.set_xlabel('Layer')
    ax6.set_ylabel('Normalized KL (0-1)')
    ax6.set_title('Normalized Trajectory Shape')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_prefix}_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_prefix}_analysis.png")

    return pca


def main(kl_csv_path, mapping_json_path, use_logits=False):
    print("Loading data...")
    df, step_to_correct, value_col = load_data(kl_csv_path, mapping_json_path, use_logits)

    print("Building trajectories...")
    trajectories, labels, steps = build_trajectories(df, step_to_correct, value_col)

    print(f"\nDataset: {len(trajectories)} samples")
    print(f"  Correct: {sum(labels == 1)}")
    print(f"  Hallucination: {sum(labels == 0)}")
    print(f"  Trajectory shape: {trajectories.shape}")

    # 提取特征
    print("\nExtracting trajectory features...")
    features = extract_trajectory_features(trajectories)

    # 分析特征
    results_df = analyze_features(features, labels)

    # 找出最显著的特征
    print("\n" + "="*80)
    print("Top Discriminative Features (p < 0.1)")
    print("="*80)
    sig_features = results_df[results_df['p_value'] < 0.1].sort_values('p_value')
    if len(sig_features) > 0:
        for _, row in sig_features.iterrows():
            direction = "↑" if row['diff'] > 0 else "↓"
            print(f"  {row['feature']}: halluc {direction} {abs(row['diff']):.4f} (p={row['p_value']:.4e})")
    else:
        print("  No significant features found (p < 0.1)")

    # 可视化
    print("\nGenerating visualizations...")
    prefix = 'trajectory_logits' if use_logits else 'trajectory_gaussian'
    visualize_trajectories(trajectories, labels, output_prefix=prefix)

    # 保存结果
    results_df.to_csv(f'{prefix}_features.csv', index=False)
    print(f"Feature analysis saved to: {prefix}_features.csv")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python analyze_trajectory.py <kl_stats.csv> <mapping.json> [--logits]")
        print("\nExample:")
        print("  python analyze_trajectory.py layer_stats_pope.csv mapping.json")
        print("  python analyze_trajectory.py layer_stats_pope_logits_kl.csv mapping.json --logits")
        sys.exit(1)

    kl_csv = sys.argv[1]
    mapping_json = sys.argv[2]
    use_logits = '--logits' in sys.argv

    main(kl_csv, mapping_json, use_logits)
