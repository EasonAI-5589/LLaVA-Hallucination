#!/bin/bash
# POPE evaluation with decoding strategies
# Usage: bash pope_decode.sh --decode pai --dataset gqa [--cfg] [--alpha 0.2] [--gamma 2.0]

# Default arguments
DECODE="greedy"
DATASET="gqa"
TOKEN=576
ALPHA=0.2
GAMMA=2.0
USE_CFG=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --decode)  DECODE="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --token)   TOKEN="$2"; shift 2 ;;
        --alpha)   ALPHA="$2"; shift 2 ;;
        --gamma)   GAMMA="$2"; shift 2 ;;
        --cfg)     USE_CFG="--pai-use-cfg"; shift ;;
        -h|--help)
            echo "Usage: $0 --decode <pai|greedy> --dataset <gqa|coco|aokvqa> [--cfg] [--alpha 0.2] [--gamma 2.0]"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# GPU setup
gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

# Paths
CKPT_DIR="/mnt/bn/bes-mllm-shared/checkpoint/LLaVA"
DATA_DIR="/mnt/bn/bes-mllm-shared/data/LLaVA/LLaVA-Eval"
CKPT="llava-v1.5-7b"

# Dataset configuration
if [ "$DATASET" == "gqa" ]; then
    SPLIT="gqa_test"
    IMAGE_FOLDER=${DATA_DIR}/gqa/data/images
    ANNO_DIR=${DATA_DIR}/pope/gqa
elif [ "$DATASET" == "aokvqa" ]; then
    SPLIT="aokvqa_test"
    IMAGE_FOLDER=${DATA_DIR}/pope/val2014
    ANNO_DIR=${DATA_DIR}/pope/aokvqa
elif [ "$DATASET" == "coco" ]; then
    SPLIT="coco_test"
    IMAGE_FOLDER=${DATA_DIR}/pope/val2014
    ANNO_DIR=${DATA_DIR}/pope/coco
else
    echo "Unknown dataset: $DATASET (use coco, gqa, or aokvqa)"
    exit 1
fi

# Output naming
PARAM="${DECODE}_vtn${TOKEN}"
[ "$DECODE" == "pai" ] && PARAM="${PARAM}_a${ALPHA}"
[ -n "$USE_CFG" ] && PARAM="${PARAM}_cfg_g${GAMMA}"

echo "==> Dataset: $DATASET, Decode: $DECODE, Token: $TOKEN, CFG: ${USE_CFG:-off}"

# Run inference
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_vqa_loader \
        --model-path ${CKPT_DIR}/${CKPT} \
        --question-file ${DATA_DIR}/pope/${SPLIT}.jsonl \
        --image-folder ${IMAGE_FOLDER} \
        --answers-file ./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${PARAM}/${CHUNKS}_${IDX}.jsonl \
        --num-chunks ${CHUNKS} \
        --chunk-idx ${IDX} \
        --visual_token_num ${TOKEN} \
        --temperature 0 \
        --conv-mode vicuna_v1 \
        --decode ${DECODE} \
        --pai-alpha ${ALPHA} \
        --pai-gamma ${GAMMA} \
        ${USE_CFG} &
done

wait

# Merge results
output_file=./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${PARAM}/merge.jsonl

> "$output_file"

for IDX in $(seq 0 $((CHUNKS-1))); do
    cat ./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${PARAM}/${CHUNKS}_${IDX}.jsonl >> "$output_file"
done

# Evaluate
python llava/eval/eval_pope.py \
    --annotation-dir ${ANNO_DIR} \
    --question-file ${DATA_DIR}/pope/${SPLIT}.jsonl \
    --result-file $output_file
