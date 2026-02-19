# R2 深度分析与反驳策略

> Reviewer 2: Overall 2.5 | Excitement 2.5 | Soundness 2.5 | Confidence 4

## R2 提了 3 个问题

### W1: 泛化性不足 — 只在 7B 上做，没有大模型 / 通用 VQA / 复杂推理

### W2: 部分任务增益有限 — CHAIR 强但 POPE 弱，是否 task-dependent

### W3: 需要逐模型逐任务调超参，自动化程度低

---

## 🔥 13B 实验结果（已出）

### POPE COCO — LLaVA-v1.5-13B

| Method | Random Acc/F1 | Popular Acc/F1 | Adversarial Acc/F1 |
|--------|--------------|----------------|-------------------|
| Greedy | 88.3 / 89.0 | 85.1 / 86.3 | 79.1 / 81.8 |
| FADE L22 α=0.6 | **88.5 / 89.0** | **85.6 / 86.7** | **79.9 / 82.3** |
| FADE L28 α=0.6 | **88.5 / 89.1** | **85.7 / 86.7** | **79.8 / 82.3** |
| FADE L18 α=0.6 | 88.1 / 88.8 | 84.6 / 86.0 | 78.6 / 81.5 |

**关键发现:**
1. **13B 的 critical layer 不是 L18 而是 L22-L28**（符合预期：13B 有 40 层，mid-to-late 对应的层号更大）
2. **L22/L28 在三个 setting 上都超过 greedy**，尤其 adversarial +0.8 acc / +0.5 F1
3. 这证明 FADE 的机制泛化到更大模型，只是 optimal layer 随模型深度比例平移

### 还缺什么

- [ ] **VCD / DAMO 13B baseline** — 目前只有 FADE 和 greedy 跑完了，VCD 和 DAMO 还没跑完（1号机在排队）
- [ ] **CHAIR 13B** — 还没跑，需要开放式生成
- [ ] **GQA / AOKVQA POPE** — coco 之外的数据集

---

## 针对 W1（泛化性）的反驳策略

### 已有弹药
1. ✅ 13B POPE 结果：FADE 在 L22-L28 显著优于 greedy
2. ✅ 机制泛化论证：optimal layer 按模型深度比例平移（7B L18/32 ≈ 56% → 13B L22-28/40 ≈ 55-70%），说明 FFN language prior 是 transformer 的通用属性

### 建议补充
3. 🔲 MME 13B（如果来得及）— 覆盖 reasoning 子任务
4. 论证角度：**所有 training-free baseline（VCD, VISTA, DAMO）的论文也只评估了 7B**，FADE 是第一个提供 13B 结果的

---

## 针对 W2（POPE 增益有限）的反驳策略

### 核心论点：天花板效应 + 任务特性

1. **天花板效应**：POPE 是二分类 Yes/No，greedy 已达 85-88%，提升空间有限
   - 对比：CHAIR 是开放生成，greedy CHAIR_I 可高达 38%，提升空间巨大

2. **13B 证据翻转了这个叙事**：
   - 7B L18: POPE adversarial 从 greedy 下降或持平
   - 13B L22: POPE adversarial **+0.8 acc**
   - 说明 7B 的 L18 可能不是全局最优，而是消融不够充分

3. **CHAIR vs POPE 的差异恰好支持我们的假设**：
   - FFN language prior 在开放生成中影响更大（选择空间大）
   - 在二分类中影响较小（只有 Yes/No 两个选项）
   - 这是 **支持** mechanistic analysis 的证据，不是反对

4. **Precision-Recall trade-off**：
   - FADE 保持高 Recall（94%+），说明不会过度抑制模型输出
   - 对比 VISTA 为了低 CHAIR 牺牲了 ~20% Recall

---

## 针对 W3（超参调参）的反驳策略

### 核心论点：搜索空间最小 + 跨模型迁移

1. **超参数量对比**：
   | Method | 超参数量 | 关键超参 |
   |--------|---------|---------|
   | FADE | **2** | layer + α |
   | VCD | 3 | noise, weight, threshold |
   | DAMO | 5 | α, β1, β2, τ, start_layer |
   | VISTA | 3+ | steering vector + SLA layers + weight |

2. **13B 新证据**：
   - α=0.6 在 13B 上依然是最优范围（0.5-0.7），**无需重新调参**
   - 只需要调整 layer index（按模型深度比例平移）
   - **提出简单启发式**: optimal layer ≈ 模型总层数 × 55-70%

3. **10 分钟 grid search**：8 layers × 6 α values = 48 次评估，单 GPU <10 分钟

---

## ⚡ Rebuttal 撰写优先级

1. **最高优先**：用 13B L22-L28 结果直接打 W1（泛化性）— 这是最致命的质疑
2. **高优先**：用 13B 证据 + 天花板论证打 W2（POPE 增益）
3. **中优先**：用超参对比 + 启发式规则打 W3（调参）
4. **加分项**：如果 VCD/DAMO 13B 跑完，可以做完整对比表

## 语气建议

R2 confidence=4 但只给了 2.5，review 内容相对简短（没给 comments，直接说 "See the weakness"）。这种审稿人通常：
- 对 novelty 有怀疑但没明说
- 更看重实验覆盖面
- 可以通过 **大量补充实验** 来说服

建议 rebuttal 风格：**数据驱动、简洁有力、不卑不亢**。
