#!/bin/bash
# POPE evaluation with decoding strategies (PAI, greedy, etc.)
# Usage: bash pope_decode.sh --decode pai --dataset gqa [--cfg] [--alpha 0.2] [--gamma 2.0]

set -e

# Defaults
DECODE="greedy"; DATASET="gqa"; TOKEN=576; ALPHA=0.2; GAMMA=2.0; USE_CFG=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --decode)  DECODE="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --token)   TOKEN="$2"; shift 2 ;;
        --alpha)   ALPHA="$2"; shift 2 ;;
        --gamma)   GAMMA="$2"; shift 2 ;;
        --cfg)     USE_CFG="--pai-use-cfg"; shift ;;
        -h|--help) echo "Usage: $0 --decode <pai|greedy> --dataset <gqa|coco|aokvqa> [--cfg] [--alpha 0.2] [--gamma 2.0]"; exit 0 ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

# Paths
CKPT_DIR="/mnt/bn/bes-mllm-shared/checkpoint/LLaVA"
DATA_DIR="/mnt/bn/bes-mllm-shared/data/LLaVA/LLaVA-Eval"
CKPT="llava-v1.5-7b"

# Dataset config
case $DATASET in
    coco)   SPLIT="coco_test";   IMG=${DATA_DIR}/pope/val2014;      ANNO=${DATA_DIR}/pope/coco ;;
    gqa)    SPLIT="gqa_test";    IMG=${DATA_DIR}/gqa/data/images;   ANNO=${DATA_DIR}/pope/gqa ;;
    aokvqa) SPLIT="aokvqa_test"; IMG=${DATA_DIR}/pope/val2014;      ANNO=${DATA_DIR}/pope/aokvqa ;;
    *) echo "Unknown dataset: $DATASET"; exit 1 ;;
esac

# Output naming
PARAM="${DECODE}_vtn${TOKEN}"
[[ "$DECODE" == "pai" ]] && PARAM="${PARAM}_a${ALPHA}"
[[ -n "$USE_CFG" ]] && PARAM="${PARAM}_cfg_g${GAMMA}"

echo "==> Dataset: $DATASET, Decode: $DECODE, CFG: ${USE_CFG:-off}"

# Multi-GPU
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} python -m llava.eval.model_vqa_loader \
        --model-path ${CKPT_DIR}/${CKPT} --question-file ${DATA_DIR}/pope/${SPLIT}.jsonl \
        --image-folder ${IMG} --answers-file ./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${PARAM}/${#GPUS[@]}_${i}.jsonl \
        --num-chunks ${#GPUS[@]} --chunk-idx ${i} --visual_token_num ${TOKEN} --temperature 0 \
        --conv-mode vicuna_v1 --decode ${DECODE} --pai-alpha ${ALPHA} --pai-gamma ${GAMMA} ${USE_CFG} &
done
wait

# Merge & Evaluate
OUT=./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${PARAM}/merge.jsonl
> "$OUT"
for i in "${!GPUS[@]}"; do cat ./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${PARAM}/${#GPUS[@]}_${i}.jsonl >> "$OUT"; done

python llava/eval/eval_pope.py --annotation-dir ${ANNO} --question-file ${DATA_DIR}/pope/${SPLIT}.jsonl --result-file $OUT
