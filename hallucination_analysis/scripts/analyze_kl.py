#!/usr/bin/env python3
"""
KL散度层级统计分析脚本
分析Llama模型各层之间的KL散度变化
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10

# 读取数据
print("读取数据...")
df = pd.read_csv('/mnt/world_foundational_model/kai/LLaVA/layer_stats.csv',
                 header=None,
                 names=['step', 'layer', 'mu_mean', 'mu_var', 'kl_div', 'var_mean', 'var_var'])

print(f"数据形状: {df.shape}")
print(f"\n数据预览:")
print(df.head(10))

# 基本统计信息
print("\n" + "="*80)
print("基本统计信息")
print("="*80)
print(df.describe())

# 每个step有多少层
layers_per_step = df.groupby('step').size().iloc[0]
total_steps = df['step'].nunique()
print(f"\n总step数: {total_steps}")
print(f"每个step的层数: {layers_per_step}")

# KL散度分析
print("\n" + "="*80)
print("KL散度统计")
print("="*80)

# 按层分析KL散度
kl_by_layer = df.groupby('layer')['kl_div'].agg(['mean', 'std', 'min', 'max', 'median'])
print("\n各层KL散度统计:")
print(kl_by_layer)

# 查找异常值
print("\n" + "="*80)
print("异常值检测")
print("="*80)

# 找出KL散度特别大的情况
kl_threshold = df['kl_div'].quantile(0.95)
print(f"\nKL散度95分位数: {kl_threshold}")
high_kl = df[df['kl_div'] > kl_threshold].sort_values('kl_div', ascending=False)
print(f"\n高KL散度样本 (前20个):")
print(high_kl[['step', 'layer', 'kl_div', 'mu_mean', 'var_mean']].head(20))

# 检查方差的异常值
var_var_threshold = df['var_var'].quantile(0.95)
print(f"\n方差的方差95分位数: {var_var_threshold}")
high_var_var = df[df['var_var'] > var_var_threshold].sort_values('var_var', ascending=False)
print(f"\n高方差变化样本 (前20个):")
print(high_var_var[['step', 'layer', 'kl_div', 'mu_var', 'var_var']].head(20))

# 层级趋势分析
print("\n" + "="*80)
print("层级趋势分析")
print("="*80)

# 计算每一层的平均KL散度
layer_avg_kl = df.groupby('layer')['kl_div'].mean()
print("\n每层平均KL散度:")
print(layer_avg_kl)

# 找出KL散度变化最大的层
kl_change = layer_avg_kl.diff()
print("\n层间KL散度变化 (当前层相对于前一层):")
print(kl_change)

# 识别关键层 (KL散度突变的层)
significant_changes = kl_change[abs(kl_change) > kl_change.std() * 2]
if len(significant_changes) > 0:
    print("\n关键层 (KL散度突变):")
    print(significant_changes)

# 可视化分析
print("\n" + "="*80)
print("生成可视化图表...")
print("="*80)

fig, axes = plt.subplots(3, 2, figsize=(16, 12))

# 1. 各层平均KL散度
ax1 = axes[0, 0]
layer_avg_kl.plot(kind='bar', ax=ax1, color='steelblue')
ax1.set_title('各层平均KL散度', fontsize=12, fontweight='bold')
ax1.set_xlabel('层编号')
ax1.set_ylabel('平均KL散度')
ax1.grid(True, alpha=0.3)

# 2. KL散度分布箱线图
ax2 = axes[0, 1]
df.boxplot(column='kl_div', by='layer', ax=ax2)
ax2.set_title('各层KL散度分布', fontsize=12, fontweight='bold')
ax2.set_xlabel('层编号')
ax2.set_ylabel('KL散度')
plt.sca(ax2)
plt.xticks(rotation=45)

# 3. 跨步骤的KL散度热力图 (采样部分step以便可视化)
ax3 = axes[1, 0]
# 采样每10个step
sample_steps = sorted(df['step'].unique())[::max(1, total_steps//50)]
heatmap_data = df[df['step'].isin(sample_steps)].pivot(index='step', columns='layer', values='kl_div')
sns.heatmap(heatmap_data, ax=ax3, cmap='YlOrRd', cbar_kws={'label': 'KL散度'})
ax3.set_title('KL散度热力图 (采样步骤)', fontsize=12, fontweight='bold')
ax3.set_xlabel('层编号')
ax3.set_ylabel('步骤')

# 4. 均值的均值和方差趋势
ax4 = axes[1, 1]
mu_stats = df.groupby('layer').agg({'mu_mean': 'mean', 'mu_var': 'mean'})
ax4_twin = ax4.twinx()
mu_stats['mu_mean'].plot(ax=ax4, color='blue', marker='o', label='均值的均值')
mu_stats['mu_var'].plot(ax=ax4_twin, color='red', marker='s', label='均值的方差')
ax4.set_title('各层均值统计趋势', fontsize=12, fontweight='bold')
ax4.set_xlabel('层编号')
ax4.set_ylabel('均值的均值', color='blue')
ax4_twin.set_ylabel('均值的方差', color='red')
ax4.legend(loc='upper left')
ax4_twin.legend(loc='upper right')
ax4.grid(True, alpha=0.3)

# 5. 方差的均值和方差趋势
ax5 = axes[2, 0]
var_stats = df.groupby('layer').agg({'var_mean': 'mean', 'var_var': 'mean'})
ax5_twin = ax5.twinx()
var_stats['var_mean'].plot(ax=ax5, color='green', marker='o', label='方差的均值')
var_stats['var_var'].plot(ax=ax5_twin, color='purple', marker='s', label='方差的方差')
ax5.set_title('各层方差统计趋势', fontsize=12, fontweight='bold')
ax5.set_xlabel('层编号')
ax5.set_ylabel('方差的均值', color='green')
ax5_twin.set_ylabel('方差的方差', color='purple')
ax5.legend(loc='upper left')
ax5_twin.legend(loc='upper right')
ax5.grid(True, alpha=0.3)

# 6. 层间KL散度变化
ax6 = axes[2, 1]
kl_change.plot(kind='bar', ax=ax6, color='coral')
ax6.set_title('层间KL散度变化', fontsize=12, fontweight='bold')
ax6.set_xlabel('层编号')
ax6.set_ylabel('KL散度变化量')
ax6.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/kl_analysis.png', dpi=300, bbox_inches='tight')
print("图表已保存到: /mnt/kl_analysis.png")

# 详细分析报告
print("\n" + "="*80)
print("详细分析结论")
print("="*80)

# 1. 整体趋势
print("\n1. 整体KL散度趋势:")
early_layers = df[df['layer'] <= 5]['kl_div'].mean()
mid_layers = df[(df['layer'] > 5) & (df['layer'] <= 20)]['kl_div'].mean()
late_layers = df[df['layer'] > 20]['kl_div'].mean()

print(f"   - 早期层 (1-5): 平均KL散度 = {early_layers:.4f}")
print(f"   - 中间层 (6-20): 平均KL散度 = {mid_layers:.4f}")
print(f"   - 后期层 (21+): 平均KL散度 = {late_layers:.4f}")

if early_layers < mid_layers < late_layers:
    print("   结论: KL散度随层深度递增，后层表示空间变化更大")
elif early_layers > late_layers:
    print("   结论: 早期层KL散度较大，随深度降低后再升高")
else:
    print("   结论: KL散度呈现复杂的非单调趋势")

# 2. 稳定性分析
print("\n2. 各层稳定性分析 (基于KL散度的标准差):")
stability = df.groupby('layer')['kl_div'].std().sort_values()
print(f"   最稳定的5层: {list(stability.head(5).index)}")
print(f"   最不稳定的5层: {list(stability.tail(5).index)}")

# 3. 异常层检测
print("\n3. 潜在问题层:")
problematic_layers = []
for layer in df['layer'].unique():
    layer_data = df[df['layer'] == layer]
    if layer_data['kl_div'].mean() > df['kl_div'].quantile(0.90):
        problematic_layers.append((layer, layer_data['kl_div'].mean()))

if problematic_layers:
    problematic_layers.sort(key=lambda x: x[1], reverse=True)
    print("   高KL散度层 (可能存在训练问题):")
    for layer, kl in problematic_layers[:5]:
        print(f"   - 层 {layer}: 平均KL散度 = {kl:.4f}")
else:
    print("   未发现异常层")

# 4. 方差分析
print("\n4. 方差统计:")
print(f"   方差的均值范围: [{df['var_mean'].min():.4f}, {df['var_mean'].max():.4f}]")
print(f"   方差的方差范围: [{df['var_var'].min():.4f}, {df['var_var'].max():.4f}]")

# 检查是否有极端方差
extreme_var = df[df['var_var'] > 1e6]
if len(extreme_var) > 0:
    print(f"\n   警告: 发现 {len(extreme_var)} 个样本的方差极端大 (>1e6)")
    print(f"   涉及层: {sorted(extreme_var['layer'].unique())}")
    print(f"   涉及步骤: {sorted(extreme_var['step'].unique())[:10]} ...")

print("\n分析完成!")
