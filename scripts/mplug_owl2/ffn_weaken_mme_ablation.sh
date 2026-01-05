#!/bin/bash
# mPLUG-Owl2 FFN Weaken MME Ablation Study
# Based on mPLUG-Owl2 POPE ablation results - optimal config: Layer=18, Strength=0.5
#
# Usage: bash scripts/mplug_owl2/ffn_weaken_mme_ablation.sh
#
# This script runs:
# 1. Baseline (Greedy) for comparison
# 2. Strength ablation (Layer=18 fixed, Strength: 0.01-0.1)
# 3. Layer ablation (Strength=0.02 fixed, Layer: 14-22)
#
# Note: MME uses lower strength values than POPE (like LLaVA MME ablation)

set -e

# Activate conda environment
source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

cd /share/project/guoyichen/llava-Hallucination

# Output log file
LOG_FILE="ffn_weaken_mplug_owl2_mme_ablation.log"

echo "=====================================" | tee -a $LOG_FILE
echo "mPLUG-Owl2 FFN Weaken MME Ablation" | tee -a $LOG_FILE
echo "Start time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE

# ==========================================
# Step 0: Run Greedy Baseline
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 0] Running Greedy Baseline..." | tee -a $LOG_FILE

bash scripts/mplug_owl2/mme_decode.sh --decode greedy 2>&1 | tee -a $LOG_FILE

echo "" | tee -a $LOG_FILE
echo "Baseline complete!" | tee -a $LOG_FILE

# ==========================================
# Step 1: Strength Ablation (Layer=18 fixed)
# Note: MME needs much lower strength than POPE
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 1] Strength Ablation (Layer=18 fixed)" | tee -a $LOG_FILE

# Strength values for MME (lower range, similar to LLaVA MME ablation)
STRENGTHS=(0.01 0.02 0.03 0.04 0.05 0.1 0.2 0.3 0.5)

for STRENGTH in "${STRENGTHS[@]}"; do
    echo "" | tee -a $LOG_FILE
    echo "========================================" | tee -a $LOG_FILE
    echo "Testing Strength=$STRENGTH, Layer=18" | tee -a $LOG_FILE
    echo "========================================" | tee -a $LOG_FILE

    bash scripts/mplug_owl2/mme_decode.sh \
        --decode ffn_weaken \
        --ffn-weaken-layer 18 \
        --ffn-weaken-strength $STRENGTH 2>&1 | tee -a $LOG_FILE
done

# ==========================================
# Step 2: Layer Ablation (Strength=0.02 fixed)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 2] Layer Ablation (Strength=0.02 fixed)" | tee -a $LOG_FILE

# Layer values to test (mPLUG-Owl2 uses LLaMA-2-7B with 32 layers)
LAYERS=(14 15 16 17 18 19 20 21 22)

for LAYER in "${LAYERS[@]}"; do
    echo "" | tee -a $LOG_FILE
    echo "========================================" | tee -a $LOG_FILE
    echo "Testing Layer=$LAYER, Strength=0.02" | tee -a $LOG_FILE
    echo "========================================" | tee -a $LOG_FILE

    bash scripts/mplug_owl2/mme_decode.sh \
        --decode ffn_weaken \
        --ffn-weaken-layer $LAYER \
        --ffn-weaken-strength 0.02 2>&1 | tee -a $LOG_FILE
done

# ==========================================
# Summary
# ==========================================
echo "" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "MME Ablation Complete!" | tee -a $LOG_FILE
echo "End time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "" | tee -a $LOG_FILE
echo "Results saved to:" | tee -a $LOG_FILE
echo "  - Log: $LOG_FILE" | tee -a $LOG_FILE
echo "  - Results: playground/data/eval/MME/answers/mplug_owl2_mme/" | tee -a $LOG_FILE
echo "" | tee -a $LOG_FILE
echo "Total experiments:" | tee -a $LOG_FILE
echo "  - Baseline: 1" | tee -a $LOG_FILE
echo "  - Strength ablation: ${#STRENGTHS[@]}" | tee -a $LOG_FILE
echo "  - Layer ablation: ${#LAYERS[@]}" | tee -a $LOG_FILE
echo "  - Total: $((1 + ${#STRENGTHS[@]} + ${#LAYERS[@]}))" | tee -a $LOG_FILE
