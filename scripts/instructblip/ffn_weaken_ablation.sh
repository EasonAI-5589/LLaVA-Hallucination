#!/bin/bash
# InstructBLIP FFN Weaken POPE Ablation Study
# Based on LLaVA ablation results - optimal config: Layer=18, Strength=0.6
#
# Usage: bash scripts/instructblip/ffn_weaken_ablation.sh
#
# This script runs:
# 1. Baseline (Greedy) for comparison
# 2. Strength ablation (Layer=18 fixed, Strength: 0.1-0.8)
# 3. Layer ablation (Strength=0.5 fixed, Layer: 14-22)

set -e

# Activate conda environment
source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

cd /share/project/guoyichen/llava-Hallucination

# Output log file
LOG_FILE="ffn_weaken_instructblip_ablation.log"
SUMMARY_FILE="results/instructblip_ffn_weaken_ablation_summary.md"

echo "=====================================" | tee -a $LOG_FILE
echo "InstructBLIP FFN Weaken POPE Ablation" | tee -a $LOG_FILE
echo "Start time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE

# Create summary file header
mkdir -p results
cat > $SUMMARY_FILE << 'EOF'
# InstructBLIP FFN Weaken 消融实验结果

> 实验日期: $(date +%Y-%m-%d)
> 模型: InstructBLIP-Vicuna-7B
> 基准: LLaVA 最优配置 (Layer=18, Strength=0.6)

---

## 一、Baseline (Greedy)

EOF

# ==========================================
# Step 0: Run Greedy Baseline
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 0] Running Greedy Baseline..." | tee -a $LOG_FILE

for DATASET in coco gqa aokvqa; do
    echo "  Dataset: $DATASET" | tee -a $LOG_FILE
    bash scripts/instructblip/pope.sh --decode greedy --dataset $DATASET 2>&1 | tee -a $LOG_FILE
done

echo "" | tee -a $LOG_FILE
echo "Baseline complete!" | tee -a $LOG_FILE

# ==========================================
# Step 1: Strength Ablation (Layer=18 fixed)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 1] Strength Ablation (Layer=18 fixed)" | tee -a $LOG_FILE

# Strength values to test (same as LLaVA ablation)
STRENGTHS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)

for STRENGTH in "${STRENGTHS[@]}"; do
    echo "" | tee -a $LOG_FILE
    echo "========================================" | tee -a $LOG_FILE
    echo "Testing Strength=$STRENGTH, Layer=18" | tee -a $LOG_FILE
    echo "========================================" | tee -a $LOG_FILE

    for DATASET in coco gqa aokvqa; do
        echo "  Dataset: $DATASET" | tee -a $LOG_FILE
        bash scripts/instructblip/pope.sh \
            --decode ffn_weaken \
            --dataset $DATASET \
            --ffn-weaken-layer 18 \
            --ffn-weaken-strength $STRENGTH 2>&1 | tee -a $LOG_FILE
    done
done

# ==========================================
# Step 2: Layer Ablation (Strength=0.5 fixed)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 2] Layer Ablation (Strength=0.5 fixed)" | tee -a $LOG_FILE

# Layer values to test (InstructBLIP uses Vicuna-7B with 32 layers)
LAYERS=(14 15 16 17 18 19 20 21 22)

for LAYER in "${LAYERS[@]}"; do
    echo "" | tee -a $LOG_FILE
    echo "========================================" | tee -a $LOG_FILE
    echo "Testing Layer=$LAYER, Strength=0.5" | tee -a $LOG_FILE
    echo "========================================" | tee -a $LOG_FILE

    for DATASET in coco gqa aokvqa; do
        echo "  Dataset: $DATASET" | tee -a $LOG_FILE
        bash scripts/instructblip/pope.sh \
            --decode ffn_weaken \
            --dataset $DATASET \
            --ffn-weaken-layer $LAYER \
            --ffn-weaken-strength 0.5 2>&1 | tee -a $LOG_FILE
    done
done

# ==========================================
# Summary
# ==========================================
echo "" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "Ablation Complete!" | tee -a $LOG_FILE
echo "End time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "" | tee -a $LOG_FILE
echo "Results saved to:" | tee -a $LOG_FILE
echo "  - Log: $LOG_FILE" | tee -a $LOG_FILE
echo "  - Results: results/instructblip/vicuna7b/pope/" | tee -a $LOG_FILE
echo "" | tee -a $LOG_FILE
echo "Total experiments:" | tee -a $LOG_FILE
echo "  - Baseline: 3 (COCO, GQA, A-OKVQA)" | tee -a $LOG_FILE
echo "  - Strength ablation: ${#STRENGTHS[@]} x 3 = $((${#STRENGTHS[@]} * 3))" | tee -a $LOG_FILE
echo "  - Layer ablation: ${#LAYERS[@]} x 3 = $((${#LAYERS[@]} * 3))" | tee -a $LOG_FILE
echo "  - Total: $((3 + ${#STRENGTHS[@]} * 3 + ${#LAYERS[@]} * 3))" | tee -a $LOG_FILE
