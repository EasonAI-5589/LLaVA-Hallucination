#!/bin/bash
# FFN Weaken MME 消融实验
# 基于 ILD MME 结果：最优 strength ≈ 0.02（比 POPE 低 35 倍）
# 预计运行时间: 1-2 小时
# 总共 17 个实验

set -e

echo "=========================================="
echo "FFN Weaken MME Ablation Experiments"
echo "Total: 17 experiments"
echo "=========================================="
echo "Start time: $(date)"

# Phase 1: Strength 消融 (Layer=18, 9 experiments)
# 细粒度搜索低 strength 区间
echo ""
echo "=== Phase 1: Strength Ablation (Layer=18) ==="
echo "Experiments: 9 strengths"

for strength in 0.01 0.02 0.03 0.04 0.05 0.1 0.2 0.3 0.5; do
    echo "[$(date +%H:%M:%S)] Running: layer=18, strength=$strength"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/mme_decode.sh \
        --decode ffn_weaken \
        --ffn-weaken-layer 18 \
        --ffn-weaken-strength $strength
done

# Phase 2: Layer 消融 (Strength=0.02, 8 experiments)
# 使用 MME 最优 strength
echo ""
echo "=== Phase 2: Layer Ablation (Strength=0.02) ==="
echo "Experiments: 8 layers (excluding 18)"

for layer in 14 15 16 17 19 20 21 22; do
    echo "[$(date +%H:%M:%S)] Running: layer=$layer, strength=0.02"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/mme_decode.sh \
        --decode ffn_weaken \
        --ffn-weaken-layer $layer \
        --ffn-weaken-strength 0.02
done

echo ""
echo "=========================================="
echo "All 17 experiments completed!"
echo "End time: $(date)"
echo "=========================================="
