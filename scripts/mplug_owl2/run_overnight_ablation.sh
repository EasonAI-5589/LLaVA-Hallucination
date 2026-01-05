#!/bin/bash
# Orchestrator script: Wait for grid search, then run overnight ablation
# 目标: Perception >= 1470

set -e

source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

cd /share/project/guoyichen/llava-Hallucination

LOG_FILE="overnight_orchestrator.log"

echo "=====================================" | tee -a $LOG_FILE
echo "Overnight Ablation Orchestrator" | tee -a $LOG_FILE
echo "Target: Perception >= 1470" | tee -a $LOG_FILE
echo "Start time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE

# ==========================================
# Step 1: 等待当前 grid search 完成
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 1] Waiting for current grid search to complete..." | tee -a $LOG_FILE

while true; do
    # 检查是否还有 model_vqa_loader 进程在运行
    RUNNING=$(ps aux | grep "model_vqa_loader.*ffn_weaken" | grep -v grep | wc -l)

    if [ "$RUNNING" -eq 0 ]; then
        # 再等30秒确认
        sleep 30
        RUNNING=$(ps aux | grep "model_vqa_loader.*ffn_weaken" | grep -v grep | wc -l)
        if [ "$RUNNING" -eq 0 ]; then
            echo "[Step 1] Grid search completed at $(date)" | tee -a $LOG_FILE
            break
        fi
    fi

    # 显示进度
    PROGRESS=$(grep -E "^\[.*\].*Layer=.*Strength=" ffn_weaken_mplug_owl2_mme_grid_search.log 2>/dev/null | tail -1)
    echo "[$(date +%H:%M:%S)] Still running: $PROGRESS" | tee -a $LOG_FILE
    sleep 60
done

# ==========================================
# Step 2: 计算并汇总 grid search 结果
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 2] Calculating grid search results..." | tee -a $LOG_FILE

PYTHON="/share/project/guoyichen/miniconda3/envs/llava/bin/python"

# 计算分数的 Python 脚本
cat << 'PYSCRIPT' > /tmp/calc_overnight_scores.py
import os
import subprocess
import re

BASE = "/share/project/guoyichen/llava-Hallucination/playground/data/eval/MME"
PYTHON = "/share/project/guoyichen/miniconda3/envs/llava/bin/python"
ANSWERS_DIR = os.path.join(BASE, "answers/mplug_owl2_mme/mplug-owl2-llama2-7b")

baseline_perc = 1459.48
target = 1470.0
best_perc = baseline_perc
best_config = "Baseline"

print("=== mPLUG-Owl2 MME Results ===")
print(f"Baseline: {baseline_perc}")
print(f"Target: {target}")
print()

results = []
for dirname in sorted(os.listdir(ANSWERS_DIR)):
    if not (dirname.startswith("ffn_weaken") or dirname.startswith("damo")):
        continue

    dir_path = os.path.join(ANSWERS_DIR, dirname)
    merge_file = os.path.join(dir_path, "merge.jsonl")

    if not os.path.isfile(merge_file):
        continue

    # Convert
    exp_path = f"mplug_owl2_mme/mplug-owl2-llama2-7b/{dirname}/merge"
    os.chdir(BASE)
    subprocess.run([PYTHON, "convert_answer_to_mme.py", "--experiment", exp_path],
                   capture_output=True)

    # Calculate
    os.chdir(os.path.join(BASE, "eval_tool"))
    result = subprocess.run([PYTHON, "calculation.py", "--results_dir", f"answers/{exp_path}"],
                           capture_output=True, text=True)

    # Parse scores
    lines = result.stdout.split('\n')
    perc = cog = None
    for i, line in enumerate(lines):
        if "total score:" in line:
            score = float(line.split(':')[1].strip())
            if perc is None:
                perc = score
            else:
                cog = score

    if perc:
        delta = perc - baseline_perc
        results.append((dirname, perc, cog or 0, delta))
        if perc > best_perc:
            best_perc = perc
            best_config = dirname

# Sort by perception score descending
results.sort(key=lambda x: -x[1])

print("Top 10 Results:")
print("-" * 60)
for i, (config, perc, cog, delta) in enumerate(results[:10]):
    marker = "🎯" if perc >= target else ("✓" if delta > 0 else "")
    print(f"{i+1}. {config}: P={perc:.2f} (Δ={delta:+.2f}) {marker}")

print()
print(f"Best: {best_config} -> {best_perc:.2f}")
if best_perc >= target:
    print(f"🎉 TARGET REACHED!")
else:
    print(f"Gap to target: {target - best_perc:.2f}")
PYSCRIPT

$PYTHON /tmp/calc_overnight_scores.py 2>&1 | tee -a $LOG_FILE

# ==========================================
# Step 3: 启动 overnight ablation
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 3] Starting overnight ablation at $(date)..." | tee -a $LOG_FILE

bash scripts/mplug_owl2/ffn_weaken_mme_overnight.sh 2>&1 | tee -a $LOG_FILE

# ==========================================
# Step 4: 最终结果汇总
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 4] Final results summary at $(date)..." | tee -a $LOG_FILE

$PYTHON /tmp/calc_overnight_scores.py 2>&1 | tee -a $LOG_FILE

echo "" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "Overnight Ablation Orchestrator Complete!" | tee -a $LOG_FILE
echo "End time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
