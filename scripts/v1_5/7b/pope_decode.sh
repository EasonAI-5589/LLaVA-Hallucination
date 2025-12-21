#!/bin/bash
# POPE evaluation with decoding strategies
# Usage: bash pope_decode.sh --decode pai --dataset coco [--cfg] [--alpha 0.2] [--gamma 2.0]
#        bash pope_decode.sh --decode vista --dataset coco --vsv [--vsv-lambda 0.1] [--sla]
#        bash pope_decode.sh --decode vti --dataset coco [--alpha-visual 0.9] [--alpha-textual 0.9]

# Default arguments
DECODE="greedy"
DATASET="coco"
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

# VTI parameters
USE_VTI_VISUAL="--vti-visual"
USE_VTI_TEXTUAL="--vti-textual"
ALPHA_VISUAL=0.9
ALPHA_TEXTUAL=0.9
NUM_DEMOS=50
VTI_DATA_DIR=""
VTI_VISUAL_PATH=""
VTI_TEXTUAL_PATH=""
DEFAULT_COCO_DIR="/mnt/bn/bes-mllm-shared/data/LLaVA/LLaVA-Eval/pope"  # Default COCO directory for VTI

# DAMO parameters
DAMO_USE_MOMENTUM="--damo-momentum"
DAMO_MOMENTUM_WEIGHT=0.3
DAMO_START_LAYER=2
DAMO_USE_SLA="--damo-sla"
DAMO_SLA_LAYERS="25,30"
DAMO_SLA_ALPHA=0.3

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
        # VTI options
        --vti-visual)      USE_VTI_VISUAL="--vti-visual"; shift ;;
        --no-vti-visual)   USE_VTI_VISUAL="--no-vti-visual"; shift ;;
        --vti-textual)     USE_VTI_TEXTUAL="--vti-textual"; shift ;;
        --no-vti-textual)  USE_VTI_TEXTUAL="--no-vti-textual"; shift ;;
        --alpha-visual)    ALPHA_VISUAL="$2"; shift 2 ;;
        --alpha-textual)   ALPHA_TEXTUAL="$2"; shift 2 ;;
        --num-demos)       NUM_DEMOS="$2"; shift 2 ;;
        --vti-data-dir)    VTI_DATA_DIR="$2"; shift 2 ;;
        --vti-visual-path) VTI_VISUAL_PATH="$2"; shift 2 ;;
        --vti-textual-path) VTI_TEXTUAL_PATH="$2"; shift 2 ;;
        # DAMO options
        --damo-momentum)        DAMO_USE_MOMENTUM="--damo-momentum"; shift ;;
        --no-damo-momentum)     DAMO_USE_MOMENTUM=""; shift ;;
        --damo-momentum-weight) DAMO_MOMENTUM_WEIGHT="$2"; shift 2 ;;
        --damo-start-layer)     DAMO_START_LAYER="$2"; shift 2 ;;
        --damo-sla)             DAMO_USE_SLA="--damo-sla"; shift ;;
        --no-damo-sla)          DAMO_USE_SLA=""; shift ;;
        --damo-sla-layers)      DAMO_SLA_LAYERS="$2"; shift 2 ;;
        --damo-sla-alpha)       DAMO_SLA_ALPHA="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 --decode <greedy|pai|vista|vti|damo> --dataset <gqa|coco|aokvqa>"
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
            echo ""
            echo "VTI options:"
            echo "  --vti-visual       Enable Visual direction (default: on)"
            echo "  --no-vti-visual    Disable Visual direction"
            echo "  --vti-textual      Enable Textual direction (default: on)"
            echo "  --no-vti-textual   Disable Textual direction"
            echo "  --alpha-visual     Visual direction strength (default: 0.9)"
            echo "  --alpha-textual    Textual direction strength (default: 0.9)"
            echo "  --num-demos        Number of demos for direction computation (default: 50)"
            echo "  --vti-data-dir     COCO data directory for VTI demos (default: ${DEFAULT_COCO_DIR})"
            echo "  --vti-visual-path  Pre-computed visual direction file"
            echo "  --vti-textual-path Pre-computed textual direction file"
            echo ""
            echo "DAMO options:"
            echo "  --damo-momentum         Enable momentum accumulation (default: on)"
            echo "  --no-damo-momentum      Disable momentum accumulation"
            echo "  --damo-momentum-weight  Momentum weight (default: 0.3)"
            echo "  --damo-start-layer      Start layer for momentum (default: 2)"
            echo "  --damo-sla              Enable Self-Logits Augmentation (default: on)"
            echo "  --no-damo-sla           Disable Self-Logits Augmentation"
            echo "  --damo-sla-layers       SLA layers (default: 25,30)"
            echo "  --damo-sla-alpha        SLA mix weight (default: 0.3)"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# GPU setup (default: 8 GPUs)
gpu_list="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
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
elif [ "$DECODE" == "vti" ]; then
    PARAM="${PARAM}_av${ALPHA_VISUAL}_at${ALPHA_TEXTUAL}"
    [ "$USE_VTI_VISUAL" == "--no-vti-visual" ] && PARAM="${PARAM}_novis"
    [ "$USE_VTI_TEXTUAL" == "--no-vti-textual" ] && PARAM="${PARAM}_notxt"
elif [ "$DECODE" == "damo" ]; then
    [ -n "$DAMO_USE_MOMENTUM" ] && PARAM="${PARAM}_mom${DAMO_MOMENTUM_WEIGHT}"
    [ -n "$DAMO_USE_SLA" ] && PARAM="${PARAM}_sla${DAMO_SLA_ALPHA}"
fi

echo "==> Dataset: $DATASET, Decode: $DECODE, Token: $TOKEN"
[ "$DECODE" == "pai" ] && echo "    PAI: alpha=${ALPHA}, CFG=${USE_CFG:-off}, gamma=${GAMMA}"
[ "$DECODE" == "vista" ] && echo "    VISTA: VSV=${USE_VSV:-off}(lambda=${VSV_LAMBDA}), SLA=${USE_SLA:-off}(alpha=${SLA_ALPHA})"
[ "$DECODE" == "vti" ] && echo "    VTI: visual=${USE_VTI_VISUAL}(alpha=${ALPHA_VISUAL}), textual=${USE_VTI_TEXTUAL}(alpha=${ALPHA_TEXTUAL})"
[ "$DECODE" == "damo" ] && echo "    DAMO: momentum=${DAMO_USE_MOMENTUM:-off}(weight=${DAMO_MOMENTUM_WEIGHT}), SLA=${DAMO_USE_SLA:-off}(alpha=${DAMO_SLA_ALPHA})"

# Set default VTI data dir to COCO if not specified
if [ "$DECODE" == "vti" ] && [ -z "$VTI_DATA_DIR" ]; then
    VTI_DATA_DIR="${DEFAULT_COCO_DIR}"
    echo "    VTI: Using default COCO directory: ${VTI_DATA_DIR}"
fi

# Build decode-specific arguments
DECODE_ARGS=""
if [ "$DECODE" == "pai" ]; then
    DECODE_ARGS="--pai-alpha ${ALPHA} --pai-gamma ${GAMMA} ${USE_CFG}"
elif [ "$DECODE" == "vista" ]; then
    DECODE_ARGS="${USE_VSV} --vista-vsv-lambda ${VSV_LAMBDA} ${USE_SLA} --vista-sla-layers ${SLA_LAYERS} --vista-sla-alpha ${SLA_ALPHA}"
elif [ "$DECODE" == "vti" ]; then
    DECODE_ARGS="${USE_VTI_VISUAL} ${USE_VTI_TEXTUAL} --vti-alpha-visual ${ALPHA_VISUAL} --vti-alpha-textual ${ALPHA_TEXTUAL} --vti-num-demos ${NUM_DEMOS}"
    [ -n "$VTI_DATA_DIR" ] && DECODE_ARGS="${DECODE_ARGS} --vti-data-dir ${VTI_DATA_DIR}"
    [ -n "$VTI_VISUAL_PATH" ] && DECODE_ARGS="${DECODE_ARGS} --vti-visual-path ${VTI_VISUAL_PATH}"
    [ -n "$VTI_TEXTUAL_PATH" ] && DECODE_ARGS="${DECODE_ARGS} --vti-textual-path ${VTI_TEXTUAL_PATH}"
elif [ "$DECODE" == "damo" ]; then
    DECODE_ARGS="${DAMO_USE_MOMENTUM} --damo-momentum-weight ${DAMO_MOMENTUM_WEIGHT} --damo-start-layer ${DAMO_START_LAYER} ${DAMO_USE_SLA} --damo-sla-layers ${DAMO_SLA_LAYERS} --damo-sla-alpha ${DAMO_SLA_ALPHA}"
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
