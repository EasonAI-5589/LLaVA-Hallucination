#!/bin/bash
# mPLUG-Owl2 FFN Weaken CHAIR Grid Search
# 基于消融结果，搜索更多 Layer × Strength 组合
#
# 发现：Layer 17/20 略好，Strength 0.01-0.03 稳定
# 策略：搜索关键层 (16-20) × 更细粒度 Strength (0.005-0.05)

set -e

source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

cd /share/project/guoyichen/llava-Hallucination

LOG_FILE="ffn_weaken_mplug_owl2_chair_grid_search.log"

echo "=====================================" | tee -a $LOG_FILE
echo "mPLUG-Owl2 FFN Weaken CHAIR Grid Search" | tee -a $LOG_FILE
echo "Start time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE

# 关键层: 16, 17, 18, 19, 20
LAYERS=(16 17 18 19 20)

# 细粒度 Strength: 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05
STRENGTHS=(0.005 0.01 0.015 0.02 0.025 0.03 0.04 0.05)

TOTAL=$((${#LAYERS[@]} * ${#STRENGTHS[@]}))
COUNT=0

for LAYER in "${LAYERS[@]}"; do
    for STRENGTH in "${STRENGTHS[@]}"; do
        COUNT=$((COUNT + 1))
        echo "" | tee -a $LOG_FILE
        echo "========================================" | tee -a $LOG_FILE
        echo "[$COUNT/$TOTAL] Layer=$LAYER, Strength=$STRENGTH" | tee -a $LOG_FILE
        echo "========================================" | tee -a $LOG_FILE

        bash scripts/mplug_owl2/chair.sh \
            --decode ffn_weaken \
            --ffn-weaken-layer $LAYER \
            --ffn-weaken-strength $STRENGTH 2>&1 | tee -a $LOG_FILE
    done
done

echo "" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "Grid Search Complete!" | tee -a $LOG_FILE
echo "End time: $(date)" | tee -a $LOG_FILE
echo "Total: $TOTAL experiments" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
