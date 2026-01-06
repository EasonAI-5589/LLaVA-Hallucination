#!/bin/bash
# FFN Weaken V2 - Alternative strategies if V1 fails
# Based on LLaVA findings: MME optimal was 0.01-0.02, much smaller than POPE
#
# New experiments:
# 1. Very small strengths (0.01-0.1) at layer 18
# 2. Different layer focus (layers 16-20 with fine-grained strength)
# 3. Negative strength (strengthen FFN instead of weaken)

set -e

source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

cd /share/project/guoyichen/llava-Hallucination

LOG_FILE="ffn_weaken_instructblip_v2.log"

echo "=====================================" | tee -a $LOG_FILE
echo "InstructBLIP FFN Weaken V2 Experiments" | tee -a $LOG_FILE
echo "Start time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE

# ==========================================
# Strategy 1: Very Small Strengths (like MME)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Strategy 1] Very Small Strengths (0.01-0.1)" | tee -a $LOG_FILE

SMALL_STRENGTHS=(0.01 0.02 0.03 0.05 0.08 0.1)

for STRENGTH in "${SMALL_STRENGTHS[@]}"; do
    echo "Testing Strength=$STRENGTH, Layer=18" | tee -a $LOG_FILE
    for DATASET in coco gqa aokvqa; do
        bash scripts/instructblip/pope.sh \
            --decode ffn_weaken \
            --dataset $DATASET \
            --ffn-weaken-layer 18 \
            --ffn-weaken-strength $STRENGTH 2>&1 | tee -a $LOG_FILE
    done
done

# ==========================================
# Strategy 2: Fine-grained layer search at optimal strength
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Strategy 2] Fine-grained Layer Search" | tee -a $LOG_FILE

# Use best strength from Strategy 1 (assume 0.05 for now, will be updated)
LAYERS=(16 17 18 19 20)
STRENGTH=0.05

for LAYER in "${LAYERS[@]}"; do
    echo "Testing Layer=$LAYER, Strength=$STRENGTH" | tee -a $LOG_FILE
    for DATASET in coco gqa aokvqa; do
        bash scripts/instructblip/pope.sh \
            --decode ffn_weaken \
            --dataset $DATASET \
            --ffn-weaken-layer $LAYER \
            --ffn-weaken-strength $STRENGTH 2>&1 | tee -a $LOG_FILE
    done
done

# ==========================================
# Strategy 3: Negative Strength (Strengthen FFN)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Strategy 3] Negative Strength (Strengthen FFN)" | tee -a $LOG_FILE

NEG_STRENGTHS=(-0.1 -0.2 -0.3)

for STRENGTH in "${NEG_STRENGTHS[@]}"; do
    echo "Testing Strength=$STRENGTH, Layer=18" | tee -a $LOG_FILE
    for DATASET in coco gqa aokvqa; do
        bash scripts/instructblip/pope.sh \
            --decode ffn_weaken \
            --dataset $DATASET \
            --ffn-weaken-layer 18 \
            --ffn-weaken-strength $STRENGTH 2>&1 | tee -a $LOG_FILE
    done
done

echo "" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "V2 Experiments Complete!" | tee -a $LOG_FILE
echo "End time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
