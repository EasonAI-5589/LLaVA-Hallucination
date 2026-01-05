#!/bin/bash
# mPLUG-Owl2 FFN Weaken MME Overnight Aggressive Ablation
# 目标: Perception >= 1470 (baseline: 1459.48)
#
# 策略:
# 1. 扩展层范围 (5-28)
# 2. 更激进的 strength 值
# 3. 多层组合 (TODO: 需要代码支持)
# 4. FFN Weaken + DAMO 组合

set -e

source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

cd /share/project/guoyichen/llava-Hallucination

LOG_FILE="ffn_weaken_mplug_owl2_mme_overnight.log"
RESULTS_FILE="ffn_weaken_mplug_owl2_mme_overnight_results.txt"

echo "=====================================" | tee -a $LOG_FILE
echo "mPLUG-Owl2 FFN Weaken MME Overnight" | tee -a $LOG_FILE
echo "Target: Perception >= 1470" | tee -a $LOG_FILE
echo "Baseline: 1459.48" | tee -a $LOG_FILE
echo "Start time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE

# 结果记录函数
record_result() {
    local config=$1
    local perc=$2
    local cog=$3
    local delta=$(echo "$perc - 1459.48" | bc)
    echo "$config | P=$perc | C=$cog | Δ=$delta" | tee -a $RESULTS_FILE

    # 检查是否达到目标
    if (( $(echo "$perc >= 1470" | bc -l) )); then
        echo "🎉 TARGET REACHED! $config -> $perc" | tee -a $LOG_FILE
        echo "🎉 TARGET REACHED! $config -> $perc" >> $RESULTS_FILE
    fi
}

# ==========================================
# Phase 1: 扩展层范围 (早期层 5-15)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "=== Phase 1: Early Layers (5-15) ===" | tee -a $LOG_FILE

EARLY_LAYERS=(5 8 10 12 14 15)
STRENGTHS=(0.01 0.02 0.03 0.05)

for LAYER in "${EARLY_LAYERS[@]}"; do
    for STR in "${STRENGTHS[@]}"; do
        echo "" | tee -a $LOG_FILE
        echo "[Phase1] Layer=$LAYER, Strength=$STR" | tee -a $LOG_FILE

        bash scripts/mplug_owl2/mme_decode.sh \
            --decode ffn_weaken \
            --ffn-weaken-layer $LAYER \
            --ffn-weaken-strength $STR 2>&1 | tee -a $LOG_FILE
    done
done

# ==========================================
# Phase 2: 扩展层范围 (后期层 21-28)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "=== Phase 2: Late Layers (21-28) ===" | tee -a $LOG_FILE

LATE_LAYERS=(21 23 25 27 28)
STRENGTHS=(0.01 0.02 0.03 0.05)

for LAYER in "${LATE_LAYERS[@]}"; do
    for STR in "${STRENGTHS[@]}"; do
        echo "" | tee -a $LOG_FILE
        echo "[Phase2] Layer=$LAYER, Strength=$STR" | tee -a $LOG_FILE

        bash scripts/mplug_owl2/mme_decode.sh \
            --decode ffn_weaken \
            --ffn-weaken-layer $LAYER \
            --ffn-weaken-strength $STR 2>&1 | tee -a $LOG_FILE
    done
done

# ==========================================
# Phase 3: 最佳层的更细粒度搜索
# Layer 17 看起来最好，尝试更多 strength
# ==========================================
echo "" | tee -a $LOG_FILE
echo "=== Phase 3: Fine-grained L17 Search ===" | tee -a $LOG_FILE

FINE_STRENGTHS=(0.001 0.002 0.003 0.005 0.008 0.06 0.07 0.08 0.1 0.15 0.2)

for STR in "${FINE_STRENGTHS[@]}"; do
    echo "" | tee -a $LOG_FILE
    echo "[Phase3] Layer=17, Strength=$STR" | tee -a $LOG_FILE

    bash scripts/mplug_owl2/mme_decode.sh \
        --decode ffn_weaken \
        --ffn-weaken-layer 17 \
        --ffn-weaken-strength $STR 2>&1 | tee -a $LOG_FILE
done

# ==========================================
# Phase 4: 尝试 DAMO 方法的不同参数
# DAMO 在 mPLUG-Owl2 上表现较好 (+1.36)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "=== Phase 4: DAMO Parameter Search ===" | tee -a $LOG_FILE

# DAMO 参数组合
DAMO_CONFIGS=(
    "0.5 0.40 0.60 -0.30"  # 降低 alpha
    "0.9 0.40 0.60 -0.30"  # 提高 alpha
    "0.7 0.30 0.50 -0.30"  # 降低 beta
    "0.7 0.50 0.70 -0.30"  # 提高 beta
    "0.7 0.60 0.80 -0.20"  # 提高 tau
    "0.7 0.60 0.80 -0.40"  # 降低 tau
    "0.7 0.70 0.90 -0.30"  # 更高 beta
    "0.7 0.20 0.40 -0.30"  # 更低 beta (like LLaVA)
)

for CONFIG in "${DAMO_CONFIGS[@]}"; do
    read -r ALPHA BETA1 BETA2 TAU <<< "$CONFIG"
    echo "" | tee -a $LOG_FILE
    echo "[Phase4] DAMO: alpha=$ALPHA, beta1=$BETA1, beta2=$BETA2, tau=$TAU" | tee -a $LOG_FILE

    bash scripts/mplug_owl2/mme_decode.sh \
        --decode damo \
        --damo-alpha $ALPHA \
        --damo-beta1 $BETA1 \
        --damo-beta2 $BETA2 \
        --damo-tau $TAU 2>&1 | tee -a $LOG_FILE
done

# ==========================================
# Phase 5: 中间层更多组合
# ==========================================
echo "" | tee -a $LOG_FILE
echo "=== Phase 5: Middle Layers Extended ===" | tee -a $LOG_FILE

MID_LAYERS=(13 14 15 16 17 18 19 20)
MID_STRENGTHS=(0.005 0.01 0.015 0.02 0.025)

for LAYER in "${MID_LAYERS[@]}"; do
    for STR in "${MID_STRENGTHS[@]}"; do
        # 跳过已经跑过的组合
        if [[ "$LAYER" -ge 16 && "$LAYER" -le 20 ]]; then
            continue
        fi
        echo "" | tee -a $LOG_FILE
        echo "[Phase5] Layer=$LAYER, Strength=$STR" | tee -a $LOG_FILE

        bash scripts/mplug_owl2/mme_decode.sh \
            --decode ffn_weaken \
            --ffn-weaken-layer $LAYER \
            --ffn-weaken-strength $STR 2>&1 | tee -a $LOG_FILE
    done
done

# ==========================================
# Summary
# ==========================================
echo "" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "Overnight Ablation Complete!" | tee -a $LOG_FILE
echo "End time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "" | tee -a $LOG_FILE
echo "Results saved to: $RESULTS_FILE" | tee -a $LOG_FILE
echo "Full log: $LOG_FILE" | tee -a $LOG_FILE
