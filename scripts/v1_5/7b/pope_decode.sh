#!/bin/bash
# POPE evaluation with decoding strategies
# Usage: bash pope_decode.sh --decode pai --dataset gqa [--cfg] [--alpha 0.2] [--gamma 2.0]
#        bash pope_decode.sh --decode vista --dataset gqa --vsv [--vsv-lambda 0.1] [--sla]

# Default arguments
DECODE="greedy"
DATASET="gqa"
TOKEN=576

# PAI parameters
ALPHA=0.2
GAMMA=2.0
USE_CFG=""

# VISTA parameters
USE_VSV=""
VSV_LAMBDA=0.1
USE_SLA=""
SLA_LAYERS="25,30"
SLA_ALPHA=0.3

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --decode)     DECODE="$2"; shift 2 ;;
        --dataset)    DATASET="$2"; shift 2 ;;
        --token)      TOKEN="$2"; shift 2 ;;
        # PAI options
        --alpha)      ALPHA="$2"; shift 2 ;;
        --gamma)      GAMMA="$2"; shift 2 ;;
        --cfg)        USE_CFG="--pai-use-cfg"; shift ;;
        # VISTA options
        --vsv)        USE_VSV="--vista-vsv"; shift ;;
        --vsv-lambda) VSV_LAMBDA="$2"; shift 2 ;;
        --sla)        USE_SLA="--vista-sla"; shift ;;
        --sla-layers) SLA_LAYERS="$2"; shift 2 ;;
        --sla-alpha)  SLA_ALPHA="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 --decode <greedy|pai|vista> --dataset <gqa|coco|aokvqa>"
            echo ""
            echo "PAI options:"
            echo "  --alpha       Attention amplification (default: 0.2)"
            echo "  --cfg         Enable CFG"
            echo "  --gamma       CFG guidance scale (default: 2.0)"
            echo ""
            echo "VISTA options:"
            echo "  --vsv         Enable Visual Steering Vector"
            echo "  --vsv-lambda  VSV strength (default: 0.1)"
            echo "  --sla         Enable Self-Logits Augmentation"
            echo "  --sla-layers  SLA layers (default: 25,30)"
            echo "  --sla-alpha   SLA mix weight (default: 0.3)"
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
if [ "$DECODE" == "pai" ]; then
    PARAM="${PARAM}_a${ALPHA}"
    [ -n "$USE_CFG" ] && PARAM="${PARAM}_cfg_g${GAMMA}"
elif [ "$DECODE" == "vista" ]; then
    [ -n "$USE_VSV" ] && PARAM="${PARAM}_vsv${VSV_LAMBDA}"
    [ -n "$USE_SLA" ] && PARAM="${PARAM}_sla${SLA_ALPHA}"
fi

echo "==> Dataset: $DATASET, Decode: $DECODE, Token: $TOKEN"
[ "$DECODE" == "pai" ] && echo "    PAI: alpha=${ALPHA}, CFG=${USE_CFG:-off}, gamma=${GAMMA}"
[ "$DECODE" == "vista" ] && echo "    VISTA: VSV=${USE_VSV:-off}(lambda=${VSV_LAMBDA}), SLA=${USE_SLA:-off}(alpha=${SLA_ALPHA})"

# Build decode-specific arguments
DECODE_ARGS=""
if [ "$DECODE" == "pai" ]; then
    DECODE_ARGS="--pai-alpha ${ALPHA} --pai-gamma ${GAMMA} ${USE_CFG}"
elif [ "$DECODE" == "vista" ]; then
    DECODE_ARGS="${USE_VSV} --vista-vsv-lambda ${VSV_LAMBDA} ${USE_SLA} --vista-sla-layers ${SLA_LAYERS} --vista-sla-alpha ${SLA_ALPHA}"
fi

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
        ${DECODE_ARGS} &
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
