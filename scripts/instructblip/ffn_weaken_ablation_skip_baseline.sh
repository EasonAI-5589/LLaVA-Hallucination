#!/bin/bash
# InstructBLIP FFN Weaken POPE Ablation - Skip Baseline (already done)

set -e

source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

cd /share/project/guoyichen/llava-Hallucination

LOG_FILE="ffn_weaken_instructblip_ablation.log"

echo "=====================================" | tee -a $LOG_FILE
echo "InstructBLIP FFN Weaken POPE Ablation" | tee -a $LOG_FILE
echo "Start time: $(date)" | tee -a $LOG_FILE
echo "(Baseline skipped - already done)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE

# ==========================================
# Step 1: Strength Ablation (Layer=18 fixed)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 1] Strength Ablation (Layer=18 fixed)" | tee -a $LOG_FILE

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

LAYERS=(14 15 16 17 19 20 21 22)  # Skip 18, already tested with 0.5 in Step 1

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

echo "" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "Ablation Complete!" | tee -a $LOG_FILE
echo "End time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
