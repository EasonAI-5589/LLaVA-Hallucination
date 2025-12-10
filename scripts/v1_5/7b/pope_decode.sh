#!/bin/bash

usage() {
    echo "Usage: $0 --decode <strategy> --token <num> [--alpha <val>] [--gamma <val>]"
    echo ""
    echo "Options:"
    echo "  --decode   Decoding strategy: greedy, sampling, beam, pai (default: greedy)"
    echo "  --token    Visual token number (default: 576)"
    echo "  --alpha    PAI alpha, attention amplification (default: 0.2)"
    echo "  --gamma    PAI gamma, CFG guidance scale (default: 1.1)"
    echo ""
    echo "Examples:"
    echo "  $0 --decode greedy --token 576"
    echo "  $0 --decode pai --token 576 --alpha 0.2 --gamma 1.1"
    exit 1
}

# Parse arguments
DECODE="greedy"
TOKEN=576
ALPHA=0.2
GAMMA=1.1

while [[ $# -gt 0 ]]; do
    case $1 in
        --decode) DECODE="$2"; shift 2 ;;
        --token)  TOKEN="$2"; shift 2 ;;
        --alpha)  ALPHA="$2"; shift 2 ;;
        --gamma)  GAMMA="$2"; shift 2 ;;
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
SPLIT="gqa_test"

# Dataset paths
if [ "$SPLIT" == "gqa_test" ]; then
    IMAGE_FOLDER=${DATA_DIR}/gqa/data/images
    ANNO_DIR=${DATA_DIR}/pope/gqa
else
    IMAGE_FOLDER=${DATA_DIR}/pope/val2014
    ANNO_DIR=${DATA_DIR}/pope/coco
fi

PARAM="${DECODE}_vtn${TOKEN}"
[ "$DECODE" == "pai" ] && PARAM="${PARAM}_a${ALPHA}_g${GAMMA}"

echo "Decode: ${DECODE}, Token: ${TOKEN}"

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
        --pai-gamma ${GAMMA} &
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
