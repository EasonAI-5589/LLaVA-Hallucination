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
  - 当前：`builder.py` 从 `storage.googleapis.com` 下载 `instruct_blip_vicuna7b_trimmed.pth`
  - 本地已有：`/share/project/guoyichen/models/AI-ModelScope/instructblip-vicuna-7b` (~30GB)
  - 不是 bug，只是不高效（有缓存后不影响）

### 其他
- [ ] 统一三个模型的脚本风格
- [ ] 添加自动化测试脚本
