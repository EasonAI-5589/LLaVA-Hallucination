# Hallucination Analysis Toolkit

LLaVA幻觉机制分析工具集

## 目录结构

```
hallucination_analysis/
├── README.md                      # 本文件
├── HALLUCINATION_ANALYSIS.md      # 分析报告
├── scripts/                       # 分析脚本
│   ├── analyze_kl.py                  # 基础KL散度分析
│   ├── analyze_kl_hallucination.py    # 高斯化KL幻觉分析
│   ├── analyze_kl_hallucination_logits.py  # Logits KL幻觉分析
│   ├── analyze_trajectory.py          # 32层轨迹特征分析
│   ├── analyze_token_prob_trajectory.py    # Yes/No概率轨迹
│   ├── analyze_decision_point.py      # 幻觉决策点分析
│   └── analyze_latent_space.py        # Latent Space投影分析
├── results/                       # 分析结果数据
│   ├── token_prob_trajectories.json   # 概率轨迹原始数据
│   ├── latent_analysis_results.json   # Latent分析原始数据
│   └── *.csv                          # 特征统计表
└── figures/                       # 可视化图片
    ├── kl_hallucination_analysis.png
    ├── kl_logits_hallucination_analysis.png
    ├── trajectory_*.png
    ├── token_prob_trajectories_visualization.png
    ├── hallucination_decision_analysis.png
    ├── flip_statistics.png
    └── latent_space_analysis.png
```

## 脚本使用说明

### 1. Token概率轨迹分析（推荐）
追踪每层Yes/No概率的变化
```bash
python scripts/analyze_token_prob_trajectory.py \
    --model-path /path/to/llava-v1.5-7b \
    --image-folder /path/to/images \
    --question-file /path/to/pope.json \
    --output-file results/token_prob.json \
    --num-samples 50
```

### 2. 决策点分析
分析幻觉样本在哪层做出错误决策
```bash
# 需要先运行analyze_token_prob_trajectory.py生成token_prob_trajectories.json
python scripts/analyze_decision_point.py
```

### 3. Latent Space分析
分析hidden states在Yes-No方向的投影
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/analyze_latent_space.py \
    --model-path /path/to/llava-v1.5-7b \
    --image-folder /path/to/images \
    --question-file /path/to/pope.json \
    --num-samples 50
```

### 4. KL散度分析
```bash
# 高斯化KL
python scripts/analyze_kl_hallucination.py \
    layer_stats_pope.csv \
    kl_mapping.json

# Logits KL
python scripts/analyze_kl_hallucination_logits.py \
    layer_stats_pope_logits_kl.csv \
    kl_mapping.json --logits
```

### 5. 轨迹特征分析
```bash
python scripts/analyze_trajectory.py \
    layer_stats_pope.csv \
    kl_mapping.json
```

## 主要发现

1. **KL散度无法区分幻觉** - 相邻层KL衡量的是"变化"而非"确定性"

2. **幻觉≠不确定** - 幻觉样本的confidence同样很高

3. **两种幻觉模式**:
   - 遗漏型：中间层曾知道答案，后来改变
   - 虚构型：从一开始就指向错误答案

4. **Layer 17-20是决策关键层** - 残差贡献最大，决策翻转发生在这里

## 依赖

```
torch
transformers
pandas
numpy
matplotlib
scipy
sklearn
tqdm
PIL
```
