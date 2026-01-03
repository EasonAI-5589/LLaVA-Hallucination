# LLaVA幻觉机制分析报告

## 1. 实验设置

- **模型**: LLaVA-v1.5-7B (32层Transformer)
- **数据集**: POPE-Adversarial (COCO)
- **样本数**: 50个样本
- **准确率**: 84% (42正确, 8幻觉)

---

## 2. 实验一：KL散度分析

### 2.1 方法
- **高斯化KL**: 将每层hidden states在sequence维度上拟合为高斯分布(μ, σ²)，计算相邻层间的KL散度
- **Logits KL**: 将每层hidden states通过lm_head投影到词表空间，计算相邻层间概率分布的KL散度

### 2.2 结果

| 方法 | 显著差异层数 (p<0.05) |
|------|----------------------|
| 高斯化KL | 0 |
| Logits KL | 0 |

![高斯化KL分析](figures/kl_hallucination_analysis.png)
![Logits KL分析](figures/kl_logits_hallucination_analysis.png)

### 2.3 结论
**KL散度无法区分幻觉和正确样本**

原因：
1. 相邻层KL衡量的是"层间变化量"，而非"答案确定性"
2. 高斯化方法在sequence维度上平均，丢失了position-specific信息
3. 幻觉样本和正确样本的层间变化模式相似

---

## 3. 实验二：轨迹分析

### 3.1 方法
将32层的KL值视为一条轨迹，提取轨迹特征：
- 基础统计：mean, std, max, min
- 形状特征：一阶差分、二阶差分
- 分段特征：浅层(1-10)、中层(11-22)、深层(23-32)
- 多项式拟合系数

### 3.2 结果

![轨迹分析](figures/trajectory_gaussian_analysis.png)

| 特征类别 | 显著特征数 (p<0.1) |
|---------|-------------------|
| 基础统计 | 0 |
| 形状特征 | 0 |
| 分段特征 | 0 |
| 多项式系数 | 0 |

### 3.3 结论
**轨迹特征也无法区分幻觉**

PCA降维后，幻觉样本(红色×)散布在正确样本(绿色●)之中，无法分离。

---

## 4. 实验三：Token概率轨迹分析

### 4.1 方法
追踪每一层softmax后，Yes和No token的概率变化：
```python
for layer in range(33):  # 0=embedding, 1-32=layers
    h_normed = norm(hidden_states[layer])
    logits = lm_head(h_normed)
    probs = softmax(logits)
    P_yes = probs[yes_token_id]
    P_no = probs[no_token_id]
```

### 4.2 结果

![Token概率轨迹](figures/token_prob_trajectories_visualization.png)

#### 关键观察：

1. **概率涌现时机**
   - Layer 0-10: P(Yes)和P(No)几乎为0
   - Layer 12-15: 概率急剧上升
   - Layer 20+: 趋于稳定

2. **正确vs幻觉的轨迹高度重合**
   - Entropy轨迹几乎完全一致
   - Confidence轨迹几乎完全一致
   - 说明幻觉不是因为"不确定"

3. **按GT标签分组后的差异**（右下图）
   - GT=Yes, Pred=Yes: P(Yes)持续上升
   - GT=No, Pred=No: P(Yes)保持低位
   - GT=Yes, Pred=No: P(Yes)**曾经很高，后来下降**
   - GT=No, Pred=Yes: P(Yes)从中间层开始飙升

---

## 5. 实验四：幻觉决策点分析

### 5.1 方法
对每个幻觉样本，找到：
- 翻转层：错误答案概率首次超过正确答案的层
- 最佳层：正确答案概率最高的层

### 5.2 结果

![幻觉决策分析](figures/hallucination_decision_analysis.png)
![翻转统计](figures/flip_statistics.png)

#### 8个幻觉样本详细分析：

| QID | GT | Pred | 翻转层 | 最佳正确层 | 最佳P(correct) | 最终P(correct) | 特点 |
|-----|-----|------|--------|-----------|---------------|----------------|------|
| 2620 | no | yes | 0 | 31 | 0.17 | 0.11 | 从未知道答案 |
| 1729 | yes | no | 2 | 18 | **0.65** | 0.03 | ⚠️曾知道答案 |
| 123 | yes | no | 2 | 18 | **0.97** | 0.14 | ⚠️曾知道答案 |
| 2070 | no | yes | 0 | 31 | 0.28 | 0.19 | 从未知道答案 |
| 2466 | no | yes | 0 | 31 | 0.57 | 0.33 | 部分知道 |
| 654 | no | yes | 0 | 31 | 0.11 | 0.09 | 从未知道答案 |
| 882 | no | yes | 0 | 31 | 0.62 | 0.36 | 部分知道 |
| 2473 | yes | no | 2 | 21 | **0.996** | 0.36 | ⚠️曾知道答案 |

### 5.3 关键发现

**两种幻觉模式：**

| 类型 | 数量 | 特征 |
|------|------|------|
| 遗漏型 (GT=Yes→Pred=No) | 3 | 中间层P(Yes)很高(0.65-0.996)，最终大幅下降 |
| 虚构型 (GT=No→Pred=Yes) | 5 | 从Layer 0开始就倾向Yes，从未接近正确答案 |

**概率下降量对比：**
- 正确样本：中位数 ~0.05
- 幻觉样本：中位数 ~0.25（高4-5倍）

---

## 6. 实验五：Latent Space分析

### 6.1 方法
1. 获取Yes和No token在unembedding matrix中的方向向量
2. 计算Yes-No方向：`d = normalize(v_yes - v_no)`
3. 分析每层hidden state在此方向上的投影
4. 分析每层残差对此方向的贡献

### 6.2 结果

![Latent Space分析](figures/latent_space_analysis.png)

#### Yes-No方向基本信息：
- Yes和No的余弦相似度: 0.2336

#### 关键观察：

1. **投影轨迹**（左上）
   - 正确和幻觉样本的平均轨迹相似
   - 无法直接区分

2. **残差贡献**（中上）
   - **Layer 17-20是决策关键层**
   - 这几层的残差贡献最大（正负波动剧烈）

3. **按GT分组的投影**（右上）
   - GT=Yes, Correct: 始终正值（指向Yes）
   - GT=No, Correct: 始终负值（指向No）
   - GT=Yes, Wrong: **Layer 15-20急剧下降，穿越0线**
   - GT=No, Wrong: 始终正值

4. **个体幻觉轨迹**（右下）
   - 橙色(GT=Yes→Pred=No): 在Layer 15-20**从正变负**
   - 紫色(GT=No→Pred=Yes): 始终在正值区域

---

## 7. 核心结论

### 7.1 KL散度为什么失败

| 原因 | 说明 |
|------|------|
| 信息丢失 | 高斯化在sequence维度平均，丢失position信息 |
| 指标错位 | 相邻层KL衡量"变化"而非"确定性" |
| 模式相似 | 幻觉和正确样本的内部处理流程相似 |

### 7.2 幻觉的本质

```
幻觉 ≠ 模型不确定
幻觉 = 模型确定地相信错误的答案
```

表现为：
- Entropy轨迹：正确和幻觉几乎一致
- Confidence轨迹：幻觉样本同样有高confidence

### 7.3 两种幻觉机制

**遗漏型幻觉 (GT=Yes → Pred=No)**
```
Layer 0-15:  h逐渐指向Yes（正确）
Layer 17-20: 残差把h推向No（关键！）
Layer 32:    h落在No区域（错误）

→ 模型"曾知道答案，但后来改变了"
```

**虚构型幻觉 (GT=No → Pred=Yes)**
```
Layer 0:     h就已经指向Yes（错误）
Layer 1-32:  保持在Yes方向
Layer 32:    h落在Yes区域（错误）

→ 模型"从未知道正确答案"
```

### 7.4 Layer 17-20的特殊性

这几层是"决策关键层"：
- 残差贡献最大
- 概率变化最剧烈
- 幻觉样本在这里"翻转"决策

---

## 8. 潜在的幻觉检测指标

基于实验发现，以下指标可能有效：

```python
# 1. 概率下降量
prob_drop = max(P_correct_across_layers) - P_correct_final
# 幻觉样本: ~0.25, 正确样本: ~0.05

# 2. 关键层波动
critical_layer_std = std(P_answer[15:25])
# 幻觉样本波动更大

# 3. 投影穿越检测
crossed_zero = any(sign(proj[i]) != sign(proj[i+1]) for i in range(15, 25))
# 遗漏型幻觉会穿越0线
```

---

## 9. 实验文件

| 文件 | 说明 |
|------|------|
| `scripts/analyze_kl_hallucination.py` | 高斯化KL散度分析 |
| `scripts/analyze_kl_hallucination_logits.py` | Logits KL散度分析 |
| `scripts/analyze_trajectory.py` | 32层轨迹特征分析 |
| `scripts/analyze_token_prob_trajectory.py` | Yes/No概率轨迹分析 |
| `scripts/analyze_decision_point.py` | 幻觉决策点分析 |
| `scripts/analyze_latent_space.py` | Latent Space投影分析 |

---

*分析日期: 2026-01-03*
