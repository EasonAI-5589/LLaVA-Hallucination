#!/bin/bash

# Fix missing InstructBLIP experiments
# 1. COCO VISTA popular/adversarial
# 2. A-OKVQA Greedy random

source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

set -e

PROJECT_DIR="/share/project/guoyichen/llava-Hallucination"
DATA_DIR="/share/project/guoyichen/eval"
cd "$PROJECT_DIR"

# GPU setup
gpu_list="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

echo "Using ${CHUNKS} GPUs: ${gpu_list}"

# Function to run single split
run_split() {
    local dataset=$1
    local decode=$2
    local split=$3
    local extra_args=$4

    local output_dir="${PROJECT_DIR}/results/instructblip/vicuna7b/pope/${dataset}/${decode}"
    local chunk_dir="${output_dir}/chunks_${split}"
    mkdir -p "$chunk_dir"

    # Set image folder
    local image_folder
    case $dataset in
        coco|aokvqa) image_folder="${DATA_DIR}/pope/val2014" ;;
        gqa) image_folder="${DATA_DIR}/gqa/data/images" ;;
    esac

    local question_file="${DATA_DIR}/pope/${dataset}/${dataset}_pope_${split}.json"

    echo ""
    echo "======================================"
    echo "Running: ${dataset} ${decode} ${split}"
    echo "Question file: ${question_file}"
    echo "======================================"

    # Run parallel inference
    for IDX in $(seq 0 $((CHUNKS-1))); do
        CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m instructblip.evaluate.model_vqa_pope \
            --model-type vicuna7b \
            --question-file "$question_file" \
            --image-folder "$image_folder" \
            --answers-file "${chunk_dir}/${CHUNKS}_${IDX}.jsonl" \
            --num-chunks ${CHUNKS} \
            --chunk-idx ${IDX} \
            --num-beams 1 \
            --max-new-tokens 10 \
            --temperature 1.0 \
            $extra_args &
    done
    wait

    # Merge results
    local answer_file="${output_dir}/answers_${split}.jsonl"
    > "$answer_file"
    for IDX in $(seq 0 $((CHUNKS-1))); do
        cat "${chunk_dir}/${CHUNKS}_${IDX}.jsonl" >> "$answer_file"
    done

    local count=$(wc -l < "$answer_file")
    echo "✅ Saved ${count} answers to ${answer_file}"
}

echo ""
echo "=========================================="
echo "  Fixing Missing InstructBLIP Experiments"
echo "=========================================="

# 1. COCO VISTA popular and adversarial
echo ""
echo "[1/3] COCO VISTA popular..."
run_split "coco" "vista" "popular" "--decode vista --vsv --vsv-lambda 0.01 --sla --sla-alpha 0.3 --sla-layers 25,30"

echo ""
echo "[2/3] COCO VISTA adversarial..."
run_split "coco" "vista" "adversarial" "--decode vista --vsv --vsv-lambda 0.01 --sla --sla-alpha 0.3 --sla-layers 25,30"

# 2. A-OKVQA Greedy random
echo ""
echo "[3/3] A-OKVQA Greedy random..."
run_split "aokvqa" "greedy" "random" "--decode greedy"

echo ""
echo "=========================================="
echo "  All missing experiments completed!"
echo "=========================================="
