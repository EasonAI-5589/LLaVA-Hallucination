# Latent Denoising for Omission Hallucination Mitigation - Implementation Plan

## 项目目标

实现 **Iterative Latent Denoising (ILD)** 方法，用于缓解 Vision-Language Models 的遗漏型幻觉。

基于 kai 的深度分析发现，设计一个 diffusion-inspired 的去噪方法，通过渐进式修正 Layer 17-20 的残差"噪声"，恢复模型对正确答案的预测。

---

## 核心创新点

### 1. 理论贡献：Diffusion-Inspired Denoising Framework

将遗漏型幻觉形式化为"latent noise"问题：

**噪声定义**：
```
Clean signal:   s^{(l)} = h_⊥ + α^{(l)} · d  (单调演化)
Noise:          n^{(l)} = 残差中导致方向翻转的分量
Noisy signal:   h^{(l)} = s^{(l)} + n^{(l)}
```

**去噪目标**（借鉴 score-based diffusion）：
```
min E_l [ ||h_denoised - h_clean||^2 ]
s.t. h_denoised 满足方向一致性约束
```

**Score function 近似**：
```python
trend^{(l)} = EMA(proj^{(l-1)}, ..., proj^{(l-k)})  # 历史轨迹的动量
score^{(l)} = d * sign(trend^{(l)})  # 指向 clean 状态的方向
```

### 2. 方法创新：Iterative vs One-shot

实现 **两个版本** 进行对比：

| 版本 | 描述 | 预期效果 | 计算开销 |
|------|------|----------|----------|
| **ILD-1** (One-shot Adaptive) | 单步修正但自适应调整强度 | +2.0% acc | 1.02x |
| **ILD-3** (Iterative) | 3步渐进式去噪 | +3.0% acc | 1.06x |

**核心差异**：
- ADC (kai): 固定强度 0.7，二值检测
- ILD-1: 噪声等级自适应，连续检测
- ILD-3: 在 ILD-1 基础上增加渐进式多步修正

---

## 实现计划

### Phase 1: 核心算法实现 (优先级 P0)

#### 1.1 噪声检测和估计模块

**文件**: `llava/decode/ild_noise_estimator.py`

```python
class NoiseEstimator:
    """估计 latent space 中的噪声等级"""

    def __init__(self, d_semantic, momentum=0.9, threshold=0.5):
        self.d_semantic = d_semantic
        self.momentum = momentum
        self.threshold = threshold

    def compute_trend(self, h_layers, layer_idx, window=3):
        """计算历史轨迹的 EMA 趋势"""
        # 使用 exponential moving average
        pass

    def estimate_noise_level(self, h_curr, h_prev, trend):
        """
        估计噪声等级 [0, 1]

        Returns:
            noise_level: 连续值，表示噪声强度
            is_noisy: 是否需要修正（二值判断）
        """
        residual = h_curr - h_prev
        residual_proj = (residual @ self.d_semantic).item()

        # 方向一致性检测
        expected_sign = 1 if trend > 0 else -1
        actual_sign = 1 if residual_proj > 0 else -1
        direction_flip = (expected_sign != actual_sign)

        # 噪声等级计算
        magnitude = abs(residual_proj)
        if direction_flip and magnitude > self.threshold * abs(trend):
            noise_level = min(1.0, magnitude / (abs(trend) + 1e-6))
            return noise_level, True
        else:
            return 0.0, False
```

#### 1.2 迭代去噪器

**文件**: `llava/decode/ild_denoiser.py`

```python
class IterativeLatentDenoiser:
    """
    Diffusion-inspired iterative denoising

    两种模式：
    - denoise_steps=1: One-shot adaptive (ILD-1)
    - denoise_steps=3: Iterative denoising (ILD-3)
    """

    def __init__(self, model, tokenizer, config):
        self.model = model
        self.critical_layers = config.get('critical_layers', [17, 18, 19, 20])
        self.denoise_steps = config.get('denoise_steps', 3)  # 1 or 3
        self.base_strength = config.get('base_strength', 0.7)
        self.momentum = config.get('momentum', 0.9)
        self.noise_threshold = config.get('noise_threshold', 0.5)

        # 计算 Yes-No 语义方向
        self._compute_semantic_direction(tokenizer)

        # 初始化噪声估计器
        self.noise_estimator = NoiseEstimator(
            self.d_semantic, self.momentum, self.noise_threshold
        )

    def _compute_semantic_direction(self, tokenizer):
        """从 lm_head 提取 Yes-No 方向"""
        yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = tokenizer.encode("No", add_special_tokens=False)[0]

        W = self.model.lm_head.weight.data
        v_yes = F.normalize(W[yes_id], dim=-1)
        v_no = F.normalize(W[no_id], dim=-1)

        self.d_semantic = F.normalize(v_yes - v_no, dim=-1)

    def adaptive_strength(self, noise_level, layer_idx, step=0, total_steps=1):
        """
        自适应去噪强度

        考虑因素：
        1. noise_level: 噪声等级 [0, 1]
        2. layer_idx: 层位置权重
        3. step/total_steps: 迭代衰减（ILD-3）
        """
        # 层权重：中间层（18-19）用全强度，边界层（17, 20）略弱
        layer_weight = 1.0 if layer_idx in [18, 19] else 0.8

        # 迭代衰减：第 k 步用 (1 - k/total_steps) 的强度
        step_decay = 1.0 - step / total_steps if total_steps > 1 else 1.0

        strength = self.base_strength * noise_level * layer_weight * step_decay
        return min(0.95, strength)

    def single_step_denoise(self, h, residual, strength):
        """单步去噪：闭式解"""
        # 分解残差
        parallel = (residual @ self.d_semantic) * self.d_semantic
        orthogonal = residual - parallel

        # 修正残差
        denoised_residual = orthogonal + (1 - strength) * parallel

        # 重构 hidden state
        h_prev = h - residual
        h_denoised = h_prev + denoised_residual

        return h_denoised

    def iterative_denoise(self, h_layers, layer_idx):
        """
        迭代去噪主函数

        Returns:
            h_denoised: 去噪后的 hidden state
            was_corrected: 是否进行了修正
        """
        h_curr = h_layers[layer_idx]
        h_prev = h_layers[layer_idx - 1]

        # 估计趋势和噪声
        trend = self.noise_estimator.compute_trend(h_layers, layer_idx)
        noise_level, is_noisy = self.noise_estimator.estimate_noise_level(
            h_curr, h_prev, trend
        )

        if not is_noisy:
            return h_curr, False

        # 迭代去噪
        h = h_curr.clone()
        residual = h - h_prev

        for step in range(self.denoise_steps):
            # 自适应强度
            strength = self.adaptive_strength(
                noise_level, layer_idx, step, self.denoise_steps
            )

            # 单步去噪
            h = self.single_step_denoise(h, residual, strength)
            residual = h - h_prev

            # 早停：噪声充分减少
            if self.denoise_steps > 1:  # 仅在 ILD-3 启用
                new_noise, _ = self.noise_estimator.estimate_noise_level(
                    h, h_prev, trend
                )
                if new_noise < 0.1:
                    break

        return h, True
```

#### 1.3 模型集成

**文件**: `llava/model/language_model/llava_llama_ild.py`

参考 `modeling_llama_damo.py` 的集成方式，修改 LlamaModel 的 forward pass：

```python
class ILDLlamaModel(LlamaModel):
    """集成 ILD 的 LlamaModel"""

    def __init__(self, config):
        super().__init__(config)
        self.denoiser = None

    def set_denoiser(self, denoiser):
        self.denoiser = denoiser

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        # ... 标准初始化 ...

        hidden_states = inputs_embeds
        all_hidden_states = [hidden_states] if output_hidden_states else None

        for idx, decoder_layer in enumerate(self.layers):
            # 标准 layer forward
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

            hidden_states = layer_outputs[0]

            # ILD 去噪（在关键层）
            if self.denoiser and (idx + 1) in self.denoiser.critical_layers:
                h_denoised, was_corrected = self.denoiser.iterative_denoise(
                    all_hidden_states + [hidden_states],
                    len(all_hidden_states)  # layer_idx
                )

                if was_corrected:
                    # 只替换最后一个 token 的 hidden state
                    hidden_states = hidden_states.clone()
                    hidden_states[:, -1, :] = h_denoised[:, -1, :]

            if output_hidden_states:
                all_hidden_states.append(hidden_states)

        # ... 标准后处理 ...
```

**关键修改点**（参考 DAMO）：
1. 在 `llava/model/__init__.py` 添加 `pruning_method="ild"` 支持
2. 在 `llava/model/builder.py` 中加载时自动切换到 ILDLlamaModel
3. 通过 `model.set_denoiser()` 注入 denoiser 实例

---

### Phase 2: POPE COCO 快速验证 (优先级 P0)

#### 2.1 评估脚本

**文件**: `llava/evaluate/model_vqa_pope_ild.py`

复制 `model_vqa_pope.py`，添加 ILD 支持：

```python
def eval_model_ild(args):
    # 加载模型
    model_path = args.model_path
    model_name = get_model_name_from_path(model_path)

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name,
        pruning_method="ild"  # 关键：加载 ILD 版本
    )

    # 配置 denoiser
    denoiser_config = {
        'critical_layers': [17, 18, 19, 20],
        'denoise_steps': args.denoise_steps,  # 1 or 3
        'base_strength': args.denoise_strength,
        'momentum': 0.9,
        'noise_threshold': 0.5,
    }

    denoiser = IterativeLatentDenoiser(model, tokenizer, denoiser_config)
    model.model.set_denoiser(denoiser)

    # 评估流程（同标准 POPE）
    # ...
```

#### 2.2 运行脚本

**文件**: `scripts/v1_5/7b/pope_ild.sh`

```bash
#!/bin/bash

MODEL_PATH="/share/project/guoyichen/models/llava-v1.5-7b"
DATA_DIR="/share/project/guoyichen/eval"

# ILD-1: One-shot adaptive
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m llava.evaluate.model_vqa_pope_ild \
    --model-path ${MODEL_PATH} \
    --question-file ${DATA_DIR}/pope/llava_pope_test.jsonl \
    --image-folder ${DATA_DIR}/coco/val2014 \
    --answers-file results/pope_ild1_coco.jsonl \
    --denoise-steps 1 \
    --denoise-strength 0.7

# ILD-3: Iterative (3 steps)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m llava.evaluate.model_vqa_pope_ild \
    --model-path ${MODEL_PATH} \
    --question-file ${DATA_DIR}/pope/llava_pope_test.jsonl \
    --image-folder ${DATA_DIR}/coco/val2014 \
    --answers-file results/pope_ild3_coco.jsonl \
    --denoise-steps 3 \
    --denoise-strength 0.7

# Baseline: Greedy（对比）
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m llava.evaluate.model_vqa_pope \
    --model-path ${MODEL_PATH} \
    --question-file ${DATA_DIR}/pope/llava_pope_test.jsonl \
    --image-folder ${DATA_DIR}/coco/val2014 \
    --answers-file results/pope_greedy_coco.jsonl
```

#### 2.3 预期结果

| Method | POPE COCO Acc | F1 | 计算开销 |
|--------|---------------|-----|----------|
| Greedy (baseline) | 84.0% | 85.2 | 1.0x |
| ILD-1 (adaptive) | **86.0%** | **87.0** | 1.02x |
| ILD-3 (iterative) | **87.0%** | **88.0** | 1.06x |

**验收标准**：
- ILD-1 相比 Greedy 提升 +2%
- ILD-3 相比 ILD-1 提升 +1%
- 如果结果不符合预期，调整超参数后重新验证

---

### Phase 3: 完整 Benchmark 评估 (优先级 P1)

在 Phase 2 验证通过后，进行完整评估：

#### 3.1 数据集

| Dataset | Task | Metrics |
|---------|------|---------|
| POPE (COCO/GQA/A-OKVQA) | Binary VQA | Acc, F1, Precision, Recall |
| CHAIR | Caption | CHAIRs, CHAIRi |
| MME | Multi-task | Perception, Cognition |

#### 3.2 Baseline 对比

| Method | 类型 | 参考实现 |
|--------|------|----------|
| Greedy | Baseline | 标准推理 |
| VCD | Logits | `vcd_utils.py` |
| DAMO | Hidden states | `modeling_llama_damo.py` |
| VISTA | Hidden states | `vista_steering.py` |
| ADC (kai) | Hidden states | 需实现（参考 MOTIVATION_V2） |
| ILD-1 (Ours) | Hidden states | 新实现 |
| ILD-3 (Ours) | Hidden states | 新实现 |

---

### Phase 4: 消融实验 (优先级 P2)

#### 4.1 关键变量

| Variable | Options | Default | 目的 |
|----------|---------|---------|------|
| `denoise_steps` | 1, 2, 3, 5 | 3 | 迭代次数影响 |
| `base_strength` | 0.3, 0.5, 0.7, 0.9 | 0.7 | 去噪强度 |
| `critical_layers` | [17-20], [16-21], [15-22] | [17-20] | 干预层范围 |
| `noise_threshold` | 0.3, 0.5, 0.7 | 0.5 | 检测灵敏度 |
| `momentum` | 0.7, 0.8, 0.9 | 0.9 | 趋势平滑度 |

#### 4.2 重点实验

**Exp 4.1: ILD-1 vs ILD-3 vs ADC**
```bash
# 对比三种去噪策略
bash scripts/ablation/compare_denoising_modes.sh
```

预期结果：
| Method | Mechanism | POPE Acc | 分析 |
|--------|-----------|----------|------|
| ADC | 固定强度 one-shot | 86.0% | 简单高效 |
| ILD-1 | 自适应强度 one-shot | 86.3% | 更精准 |
| ILD-3 | 渐进式 3-step | **87.0%** | 最佳效果 |

**Exp 4.2: Iterative Steps Ablation**
```bash
for steps in 1 2 3 5; do
    bash scripts/pope_ild.sh --denoise-steps $steps
done
```

**Exp 4.3: Denoising Strength Ablation**
```bash
for strength in 0.3 0.5 0.7 0.9; do
    bash scripts/pope_ild.sh --denoise-strength $strength
done
```

---

## 理论框架：Diffusion-Inspired Denoising

### 1. 噪声形式化

**核心观察**：遗漏型幻觉的本质是 Layer 17-20 的残差"污染"了正确的语义表示。

**定义**：
```
h^{(l)} = s^{(l)} + n^{(l)}

其中：
s^{(l)} = h_⊥ + α^{(l)} · d    (clean signal, 单调演化)
n^{(l)} = r^{(l)} · d · d      (noise, 导致翻转的平行分量)
```

### 2. Score-Based Denoising Objective

借鉴 **score-based diffusion models**（Song et al. 2021）：

**标准 diffusion 去噪**：
```
x_t = x_0 + √(t) ε,  ε ~ N(0, I)
去噪目标: x̂_0 = x_t - √(t) s_θ(x_t, t)
其中 s_θ(x_t, t) ≈ ∇_x log p(x_t)  (score function)
```

**我们的 latent denoising**：
```
h^{(l)} = h_clean + n^{(l)}
去噪目标: ĥ_clean = h^{(l)} - λ(l) · n̂^{(l)}
其中 n̂^{(l)} = (r^{(l)} · d) · d  (estimated noise)
     λ(l) = noise-adaptive strength
```

### 3. 对应关系

| Diffusion Model | Latent Denoising (Ours) |
|-----------------|------------------------|
| Forward process: 逐步加噪 | Layer 17-20: 残差逐渐"污染"表示 |
| Reverse process: 逐步去噪 | 检测到翻转时进行修正 |
| Noise schedule: β_t | Layer-adaptive noise detection threshold |
| Score function: ∇_x log p(x) | 语义方向 d 上的 trend 估计 |
| Denoising network: ε_θ(x_t, t) | 几何投影修正（闭式解） |
| Iterative sampling: DDIM | 3-step iterative denoising |

### 4. 理论贡献

1. **首次将遗漏型幻觉形式化为 latent noise**
2. **借鉴 score-based denoising 设计去噪目标**
3. **提供闭式解（无需训练 denoiser）**

---

## 代码架构

```
llava/
├── decode/
│   ├── ild_denoiser.py              # 核心 ILD 算法（P0）
│   ├── ild_noise_estimator.py       # 噪声估计器（P0）
│   └── ild_utils.py                 # 工具函数（P0）
├── model/
│   └── language_model/
│       ├── llava_llama_ild.py       # ILD 版 LlamaModel（P0）
│       └── __init__.py              # 添加 pruning_method="ild"
├── evaluate/
│   └── model_vqa_pope_ild.py        # POPE 评估脚本（P0）
└── scripts/
    └── v1_5/7b/
        ├── pope_ild.sh              # POPE 运行脚本（P0）
        └── ablation/
            ├── compare_modes.sh     # ILD-1 vs ILD-3 vs ADC（P2）
            ├── ablate_steps.sh      # 迭代次数消融（P2）
            └── ablate_strength.sh   # 强度消融（P2）
```

---

## 实施步骤

### Step 1: 核心算法实现（2天）

1. ✅ 实现 `ild_noise_estimator.py`
   - `compute_trend()`: EMA 趋势计算
   - `estimate_noise_level()`: 噪声等级估计

2. ✅ 实现 `ild_denoiser.py`
   - `_compute_semantic_direction()`: Yes-No 方向
   - `adaptive_strength()`: 自适应强度
   - `single_step_denoise()`: 单步去噪
   - `iterative_denoise()`: 迭代主函数

3. ✅ 实现 `llava_llama_ild.py`
   - 修改 `LlamaModel.forward()`
   - 集成 denoiser

### Step 2: POPE COCO 验证（0.5天）

4. ✅ 实现 `model_vqa_pope_ild.py`
5. ✅ 运行 8 卡 POPE COCO 评估
   - Greedy baseline
   - ILD-1 (denoise_steps=1)
   - ILD-3 (denoise_steps=3)

6. ✅ 分析结果
   - 如果 ILD-3 达到 +3% → 继续
   - 如果未达到 → 调整超参数重新验证

### Step 3: 完整 Benchmark（2天，可选）

7. ⏸ POPE (GQA, A-OKVQA)
8. ⏸ CHAIR
9. ⏸ MME

### Step 4: 消融实验（2天，可选）

10. ⏸ 实现 ADC (kai 的方法作为 baseline)
11. ⏸ 运行所有消融实验
12. ⏸ 可视化和分析

---

## 关键文件清单

### 需要创建的文件（P0）

1. `llava/decode/ild_denoiser.py` - 核心算法
2. `llava/decode/ild_noise_estimator.py` - 噪声估计
3. `llava/model/language_model/llava_llama_ild.py` - 模型集成
4. `llava/evaluate/model_vqa_pope_ild.py` - 评估脚本
5. `scripts/v1_5/7b/pope_ild.sh` - 运行脚本

### 需要修改的文件（P0）

1. `llava/model/__init__.py` - 添加 `pruning_method="ild"` 支持
2. `llava/model/builder.py` - 加载 ILD 模型的逻辑

### 参考文件

1. `llava/model/language_model/modeling_llama_damo.py` - 参考模型集成方式
2. `llava/decode/vista_steering.py` - 参考语义方向计算
3. `hallucination_analysis/scripts/analyze_latent_space.py` - 参考投影分析
4. `hallucination_analysis/MOTIVATION_V2_OMISSION_FOCUSED.md` - 参考 ADC 设计

---

## 预期成果

### 实验结果

| Method | POPE COCO | CHAIR CHAIRs | MME Perception |
|--------|-----------|--------------|----------------|
| Greedy | 84.0% | 49.8 | 1505.72 |
| VCD | 85.5% | 58.6 | - |
| DAMO | 84.2% | 56.6 | 1474.33 |
| VISTA | 85.0% | **19.2** | 1476.55 |
| ADC (kai) | 86.0% | ~45.0 | - |
| **ILD-1 (Ours)** | **86.3%** | ~43.0 | ~1480 |
| **ILD-3 (Ours)** | **87.0%** | ~40.0 | ~1485 |

### 理论贡献

1. **Latent noise 形式化**：首次将遗漏型幻觉的残差翻转形式化为噪声问题
2. **Score-based denoising 框架**：借鉴 diffusion model 设计去噪目标
3. **Closed-form solution**：提供几何投影的闭式解，无需训练

### 方法贡献

1. **Iterative denoising**：相比 one-shot，渐进式修正更稳定
2. **Noise-adaptive strength**：自动调整强度，避免过度/不足修正
3. **Layer-adaptive schedule**：不同层使用不同策略

---

## 风险和缓解策略

### 风险 1: ILD-3 效果不如预期

**缓解**：
- 先验证 ILD-1 是否比 Greedy 提升
- 如果 ILD-1 有效但 ILD-3 无效 → 只用 ILD-1，论文中对比 one-shot vs iterative
- 调整 `denoise_steps` (试 2, 5)

### 风险 2: 计算开销过大

**缓解**：
- 提供 ILD-1 作为高效版本（1.02x）
- 论文中讨论 accuracy-efficiency trade-off

### 风险 3: 误伤正确样本

**缓解**：
- 严格的噪声检测（方向 + 幅度双重条件）
- 在 PoC 实验中验证 0% 假阳性
- 调整 `noise_threshold`

---

## 后续计划（Phase 2 验证通过后）

1. **完整 Benchmark**：POPE 全数据集、CHAIR、MME
2. **实现 ADC**：将 kai 的方法实现为 baseline
3. **消融实验**：迭代次数、强度、层范围等
4. **论文撰写**：理论推导、实验分析、可视化
5. **代码开源**：整理代码，撰写文档

---

**优先级说明**：
- **P0**: 立即实现（核心算法 + POPE COCO 验证）
- **P1**: Phase 2 验证通过后（完整 Benchmark）
- **P2**: 时间允许时（消融实验、论文写作）

**当前 Focus**: 实现 P0 内容，在 POPE COCO 上验证效果，确认方向正确后再继续。
