#!/bin/bash

usage() {
    echo "Usage: $0 --decode <strategy> [options]"
    echo ""
    echo "Options:"
    echo "  --decode   Decoding strategy: greedy, sampling, beam, pai (default: greedy)"
    echo "  --dataset  Dataset: coco, gqa, aokvqa (default: gqa)"
    echo "  --token    Visual token number (default: 576)"
    echo "  --alpha    PAI alpha, attention amplification (default: 0.2)"
    echo "  --cfg      Enable CFG (doubles inference time)"
    echo "  --gamma    PAI gamma, CFG guidance scale (default: 2.0)"
    echo ""
    echo "Examples:"
    echo "  $0 --decode pai --dataset gqa                    # Attention only"
    echo "  $0 --decode pai --dataset gqa --cfg              # Attention + CFG"
    echo "  $0 --decode pai --dataset gqa --cfg --gamma 2.0  # Attention + CFG with gamma"
    exit 1
}

# Parse arguments
DECODE="greedy"
DATASET="gqa"
TOKEN=576
ALPHA=0.2
USE_CFG=false
GAMMA=2.0

while [[ $# -gt 0 ]]; do
    case $1 in
        --decode)  DECODE="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --token)   TOKEN="$2"; shift 2 ;;
        --alpha)   ALPHA="$2"; shift 2 ;;
        --cfg)     USE_CFG=true; shift ;;
        --gamma)   GAMMA="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

CKPT_DIR="/mnt/bn/bes-mllm-shared/checkpoint/LLaVA"
DATA_DIR="/mnt/bn/bes-mllm-shared/data/LLaVA/LLaVA-Eval"
CKPT="llava-v1.5-7b"

# Dataset configuration
case $DATASET in
    coco)
        SPLIT="coco_test"
        IMAGE_FOLDER=${DATA_DIR}/pope/val2014
        ANNO_DIR=${DATA_DIR}/pope/coco
        ;;
    gqa)
        SPLIT="gqa_test"
        IMAGE_FOLDER=${DATA_DIR}/gqa/data/images
        ANNO_DIR=${DATA_DIR}/pope/gqa
        ;;
    aokvqa)
        SPLIT="aokvqa_test"
        IMAGE_FOLDER=${DATA_DIR}/pope/val2014
        ANNO_DIR=${DATA_DIR}/pope/aokvqa
        ;;
    *)
        echo "Unknown dataset: $DATASET (use coco, gqa, or aokvqa)"
        exit 1
        ;;
esac

PARAM="${DECODE}_vtn${TOKEN}"
[ "$DECODE" == "pai" ] && PARAM="${PARAM}_a${ALPHA}"
[ "$USE_CFG" == "true" ] && PARAM="${PARAM}_cfg_g${GAMMA}"

echo "Dataset: ${DATASET}, Decode: ${DECODE}, Token: ${TOKEN}, CFG: ${USE_CFG}"

# Build CFG flag
CFG_FLAG=""
[ "$USE_CFG" == "true" ] && CFG_FLAG="--pai-use-cfg"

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
        ${CFG_FLAG} &
done

wait

output_file=./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${PARAM}/merge.jsonl
> "$output_file"
for IDX in $(seq 0 $((CHUNKS-1))); do
    cat ./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${PARAM}/${CHUNKS}_${IDX}.jsonl >> "$output_file"
done

python llava/eval/eval_pope.py \
    --annotation-dir ${ANNO_DIR} \
    --question-file ${DATA_DIR}/pope/${SPLIT}.jsonl \
    --result-file $output_file
