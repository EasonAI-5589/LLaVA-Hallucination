# TODO List

## 实验待完成

### InstructBLIP
- [ ] COCO POPE VISTA popular/adversarial (random done)
- [ ] A-OKVQA POPE Greedy random (popular/adversarial done)

### mPLUG-Owl2
- [ ] POPE + VISTA
- [ ] CHAIR + DAMO
- [ ] CHAIR + VISTA

---

## 技术优化 (低优先级)

### InstructBLIP 模型加载优化
- [ ] 移除 Google Storage 下载，改用本地 ModelScope 权重
  - **当前问题**：`builder.py` 从 `storage.googleapis.com` 下载 `instruct_blip_vicuna7b_trimmed.pth`
  - **本地已有**：`/share/project/guoyichen/models/AI-ModelScope/instructblip-vicuna-7b` (~30GB)
  - **影响**：不是 bug，只是首次运行需要下载（有缓存后不影响）
  - **修改方案**：
    ```python
    # instructblip/model/builder.py
    # 方案1: 直接使用本地路径
    LOCAL_PRETRAINED_PATH = "/share/project/guoyichen/models/AI-ModelScope/instructblip-vicuna-7b"

    # 方案2: 使用 HuggingFace 格式加载（需要验证格式兼容性）
    # ModelScope 的模型可能已经是完整权重，不需要额外的 .pth 文件

    # 修改 load_instructblip_model() 函数：
    # - 检查本地是否有完整模型
    # - 如果有，跳过 load_from_pretrained(url)
    # - 直接从本地加载所有权重
    ```

### 其他
- [ ] 统一三个模型的脚本风格
- [ ] 添加自动化测试脚本
