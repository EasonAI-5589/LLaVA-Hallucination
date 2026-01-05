#!/bin/bash
# FFN Weaken 全面消融实验
# 预计运行时间: 8-10 小时
# 总共 54 个实验

set -e

echo "=========================================="
echo "FFN Weaken Ablation Experiments"
echo "Total: 54 experiments"
echo "=========================================="
echo "Start time: $(date)"

# Phase 1: Strength 消融 (Layer=18, 30 experiments)
echo ""
echo "=== Phase 1: Strength Ablation (Layer=18) ==="
echo "Experiments: 10 strengths x 3 datasets = 30"

for dataset in coco gqa aokvqa; do
    echo ""
    echo "--- Dataset: $dataset ---"
    for strength in 0.1 0.2 0.3 0.4 0.45 0.5 0.55 0.6 0.7 0.8; do
        echo "[$(date +%H:%M:%S)] Running: $dataset, layer=18, strength=$strength"
        CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
            --decode ffn_weaken \
            --dataset $dataset \
            --ffn-weaken-layer 18 \
            --ffn-weaken-strength $strength
    done
done

# Phase 2: Layer 消融 (Strength=0.5, 24 experiments)
echo ""
echo "=== Phase 2: Layer Ablation (Strength=0.5) ==="
echo "Experiments: 8 layers x 3 datasets = 24"

for dataset in coco gqa aokvqa; do
    echo ""
    echo "--- Dataset: $dataset ---"
    for layer in 14 15 16 17 19 20 21 22; do
        echo "[$(date +%H:%M:%S)] Running: $dataset, layer=$layer, strength=0.5"
        CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/pope_decode.sh \
            --decode ffn_weaken \
            --dataset $dataset \
            --ffn-weaken-layer $layer \
            --ffn-weaken-strength 0.5
    done
done

echo ""
echo "=========================================="
echo "All 54 experiments completed!"
echo "End time: $(date)"
echo "=========================================="
