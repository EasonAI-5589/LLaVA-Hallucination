#!/bin/bash

gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -ra GPULIST <<< "$gpu_list"

CHUNKS=${#GPULIST[@]}

CKPT_DIR="/mnt/bn/bes-mllm-shared/checkpoint/LLaVA"
DATA_DIR="/mnt/bn/bes-mllm-shared/data/LLaVA/LLaVA-Eval"

CKPT="llava-v1.5-7b"
SPLIT="gqa_test"  # coco_test, gqa_test, aokvqa_test

# 根据数据集设置图片目录和annotation目录
if [ "$SPLIT" == "gqa_test" ]; then
    IMAGE_FOLDER=${DATA_DIR}/gqa/data/images
    ANNO_DIR=${DATA_DIR}/pope/gqa
elif [ "$SPLIT" == "aokvqa_test" ]; then
    IMAGE_FOLDER=${DATA_DIR}/pope/val2014
    ANNO_DIR=${DATA_DIR}/pope/aokvqa
else
    IMAGE_FOLDER=${DATA_DIR}/pope/val2014
    ANNO_DIR=${DATA_DIR}/pope/coco
fi

METHOD=${1}
TOKEN=${2}
PARAM="vtn_${TOKEN}"

for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_vqa_loader \
        --model-path ${CKPT_DIR}/${CKPT} \
        --question-file ${DATA_DIR}/pope/${SPLIT}.jsonl \
        --image-folder ${IMAGE_FOLDER} \
        --answers-file ./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${METHOD}/${PARAM}/${CHUNKS}_${IDX}.jsonl \
        --num-chunks ${CHUNKS} \
        --chunk-idx ${IDX} \
        --pruning_method ${METHOD} \
        --visual_token_num ${TOKEN} \
        --temperature 0 \
        --conv-mode vicuna_v1 &
done

wait

output_file=./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${METHOD}/${PARAM}/merge.jsonl

> "$output_file"

for IDX in $(seq 0 $((CHUNKS-1))); do
    cat ./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${METHOD}/${PARAM}/${CHUNKS}_${IDX}.jsonl >> "$output_file"
done

python llava/eval/eval_pope.py \
    --annotation-dir ${ANNO_DIR} \
    --question-file ${DATA_DIR}/pope/${SPLIT}.jsonl \
    --result-file $output_file
