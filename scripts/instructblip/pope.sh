#!/bin/bash

# InstructBLIP POPE Evaluation Script with Multi-GPU Support
# Usage:
#   Greedy: bash scripts/instructblip/pope.sh --dataset coco
#   PAI:    bash scripts/instructblip/pope.sh --dataset coco --decode pai
#   VISTA:  bash scripts/instructblip/pope.sh --dataset coco --decode vista --vsv --vsv-lambda 0.01
#   VCD:    bash scripts/instructblip/pope.sh --dataset coco --decode vcd --vcd-noise-step 999
#   DAMO:   bash scripts/instructblip/pope.sh --dataset coco --decode damo

# Activate conda environment
source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

# Force offline mode to avoid HuggingFace SSL issues
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

set -e

# Default values
MODEL_TYPE="vicuna7b"
DATASET="coco"
DECODE="greedy"

# PAI defaults
PAI_ALPHA=0.2
PAI_GAMMA=1.1
PAI_CFG="--pai-cfg"

# VISTA defaults (per-sample VSV, official approach)
VSV=""
VSV_LAMBDA=0.01
VSV_LAYERS=""
SLA=""
SLA_LAYERS="25,30"
SLA_ALPHA=0.3

# VCD defaults
VCD_ALPHA=1.0
VCD_BETA=0.1
VCD_NOISE_STEP=999

# DAMO defaults - SELF-PORTED using LLaVA hyperparameters from Table 6
# ⚠️ NOTE: DAMO paper did NOT test InstructBLIP!
# We use LLaVA's hyperparameters because:
#   - InstructBLIP uses Vicuna-7B (same as LLaVA-1.5)
#   - Both have 32-layer LlamaForCausalLM decoder
# Source: ICLR 2025 Table 6 - LLaVA-1.5 POPE row
DAMO_ALPHA=0.7
DAMO_BETA1=0.20
DAMO_BETA2=0.40
DAMO_TAU=-0.30
# start_layer=16: monitor second half of 32 layers (paper shows hallucination surges in later layers)
DAMO_START_LAYER=16

# FFN Weaken defaults - based on LLaVA ablation results
# POPE optimal: Layer=18, Strength=0.6
FFN_WEAKEN_LAYER=18
FFN_WEAKEN_STRENGTH=0.6

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model-type)
            MODEL_TYPE="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --decode)
            DECODE="$2"
            shift 2
            ;;
        # PAI options
        --pai-alpha)
            PAI_ALPHA="$2"
            shift 2
            ;;
        --pai-gamma)
            PAI_GAMMA="$2"
            shift 2
            ;;
        --no-pai-cfg)
            PAI_CFG=""
            shift
            ;;
        # VISTA options
        --vsv)
            VSV="--vsv"
            shift
            ;;
        --vsv-lambda)
            VSV_LAMBDA="$2"
            shift 2
            ;;
        --vsv-layers)
            VSV_LAYERS="--vsv-layers $2"
            shift 2
            ;;
        --sla)
            SLA="--sla"
            shift
            ;;
        --sla-layers)
            SLA_LAYERS="$2"
            shift 2
            ;;
        --sla-alpha)
            SLA_ALPHA="$2"
            shift 2
            ;;
        # VCD options
        --vcd-alpha)
            VCD_ALPHA="$2"
            shift 2
            ;;
        --vcd-beta)
            VCD_BETA="$2"
            shift 2
            ;;
        --vcd-noise-step)
            VCD_NOISE_STEP="$2"
            shift 2
            ;;
        # DAMO options
        --damo-alpha)
            DAMO_ALPHA="$2"
            shift 2
            ;;
        --damo-beta1)
            DAMO_BETA1="$2"
            shift 2
            ;;
        --damo-beta2)
            DAMO_BETA2="$2"
            shift 2
            ;;
        --damo-tau)
            DAMO_TAU="$2"
            shift 2
            ;;
        --damo-start-layer)
            DAMO_START_LAYER="$2"
            shift 2
            ;;
        # FFN Weaken options
        --ffn-weaken-layer)
            FFN_WEAKEN_LAYER="$2"
            shift 2
            ;;
        --ffn-weaken-strength)
            FFN_WEAKEN_STRENGTH="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# GPU setup (default: 8 GPUs)
gpu_list="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

echo "======================================"
echo "Using ${CHUNKS} GPUs: ${gpu_list}"
echo "======================================"

# Paths
PROJECT_DIR=$(dirname $(dirname $(dirname $(realpath $0))))
OUTPUT_DIR="${PROJECT_DIR}/results/instructblip/${MODEL_TYPE}/pope/${DATASET}/${DECODE}"

# Data directory (same as LLaVA/mPLUG-Owl2 scripts)
DATA_DIR="${DATA_DIR:-/share/project/guoyichen/eval}"

# POPE directory (annotation files)
POPE_DIR="${DATA_DIR}/pope/${DATASET}"

# Image folder based on dataset
case $DATASET in
    coco)
        IMAGE_FOLDER="${DATA_DIR}/pope/val2014"
        QUESTION_FILES=(
            "coco_pope_random.json"
            "coco_pope_popular.json"
            "coco_pope_adversarial.json"
        )
        ;;
    gqa)
        IMAGE_FOLDER="${DATA_DIR}/gqa/data/images"
        QUESTION_FILES=(
            "gqa_pope_random.json"
            "gqa_pope_popular.json"
            "gqa_pope_adversarial.json"
        )
        ;;
    aokvqa)
        IMAGE_FOLDER="${DATA_DIR}/pope/val2014"
        QUESTION_FILES=(
            "aokvqa_pope_random.json"
            "aokvqa_pope_popular.json"
            "aokvqa_pope_adversarial.json"
        )
        ;;
    *)
        echo "Unknown dataset: $DATASET"
        echo "Supported datasets: coco, gqa, aokvqa"
        exit 1
        ;;
esac

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "======================================"
echo "InstructBLIP POPE Evaluation"
echo "======================================"
echo "Model Type: $MODEL_TYPE"
echo "Dataset: $DATASET"
echo "Decode Method: $DECODE"
echo "Image Folder: $IMAGE_FOLDER"
echo "Output Dir: $OUTPUT_DIR"
echo "======================================"

# Build decode-specific arguments
DECODE_ARGS=""
case $DECODE in
    greedy)
        DECODE_ARGS="--decode greedy"
        ;;
    pai)
        DECODE_ARGS="--decode pai --pai-alpha $PAI_ALPHA --pai-gamma $PAI_GAMMA $PAI_CFG"
        echo "PAI: alpha=$PAI_ALPHA, gamma=$PAI_GAMMA"
        ;;
    vista)
        # Per-sample VSV computation (official approach)
        DECODE_ARGS="--decode vista $VSV --vsv-lambda $VSV_LAMBDA $VSV_LAYERS $SLA --sla-layers $SLA_LAYERS --sla-alpha $SLA_ALPHA"
        echo "VISTA: vsv=$VSV, vsv_lambda=$VSV_LAMBDA, sla=$SLA, sla_alpha=$SLA_ALPHA"
        echo "⚠️  Note: Per-sample VSV computation (official, slower)"
        ;;
    vcd)
        DECODE_ARGS="--decode vcd --vcd-alpha $VCD_ALPHA --vcd-beta $VCD_BETA --vcd-noise-step $VCD_NOISE_STEP"
        echo "VCD: alpha=$VCD_ALPHA, beta=$VCD_BETA, noise_step=$VCD_NOISE_STEP"
        ;;
    damo)
        DECODE_ARGS="--decode damo --damo-alpha $DAMO_ALPHA --damo-beta1 $DAMO_BETA1 --damo-beta2 $DAMO_BETA2 --damo-tau $DAMO_TAU --damo-start-layer $DAMO_START_LAYER"
        echo "DAMO: alpha=$DAMO_ALPHA, beta1=$DAMO_BETA1, beta2=$DAMO_BETA2, tau=$DAMO_TAU, start_layer=$DAMO_START_LAYER"
        echo "⚠️  WARNING: DAMO paper did NOT test InstructBLIP! This is our own adaptation."
        ;;
    ffn_weaken)
        DECODE_ARGS="--decode ffn_weaken --ffn-weaken-layer $FFN_WEAKEN_LAYER --ffn-weaken-strength $FFN_WEAKEN_STRENGTH"
        echo "FFN Weaken: layer=$FFN_WEAKEN_LAYER, strength=$FFN_WEAKEN_STRENGTH"
        ;;
    *)
        echo "Unknown decode method: $DECODE"
        echo "Supported: greedy, pai, vista, vcd, damo, ffn_weaken"
        exit 1
        ;;
esac
echo "======================================"

# Run evaluation for each question file
for QUESTION_FILE in "${QUESTION_FILES[@]}"; do
    SPLIT=$(echo $QUESTION_FILE | sed 's/.*_pope_//' | sed 's/.json//')
    SPLIT_OUTPUT_DIR="${OUTPUT_DIR}/chunks_${SPLIT}"
    mkdir -p "$SPLIT_OUTPUT_DIR"

    echo ""
    echo "Processing $SPLIT split with ${CHUNKS} GPUs..."
    echo "Question file: ${POPE_DIR}/${QUESTION_FILE}"

    # Run parallel inference on all GPUs
    for IDX in $(seq 0 $((CHUNKS-1))); do
        CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m instructblip.evaluate.model_vqa_pope \
            --model-type "$MODEL_TYPE" \
            --question-file "${POPE_DIR}/${QUESTION_FILE}" \
            --image-folder "$IMAGE_FOLDER" \
            --answers-file "${SPLIT_OUTPUT_DIR}/${CHUNKS}_${IDX}.jsonl" \
            --num-chunks ${CHUNKS} \
            --chunk-idx ${IDX} \
            --num-beams 1 \
            --max-new-tokens 10 \
            --temperature 1.0 \
            $DECODE_ARGS &
    done

    # Wait for all parallel jobs to complete
    wait

    # Merge results
    ANSWER_FILE="${OUTPUT_DIR}/answers_${SPLIT}.jsonl"
    > "$ANSWER_FILE"
    for IDX in $(seq 0 $((CHUNKS-1))); do
        cat "${SPLIT_OUTPUT_DIR}/${CHUNKS}_${IDX}.jsonl" >> "$ANSWER_FILE"
    done

    echo "Saved answers to $ANSWER_FILE"
    echo "Completed $SPLIT split"
done

echo ""
echo "======================================"
echo "Evaluation completed!"
echo "Results saved to: $OUTPUT_DIR"
echo "======================================"

# Run POPE evaluation script if available
EVAL_SCRIPT="${PROJECT_DIR}/llava/eval/eval_pope.py"
if [ -f "$EVAL_SCRIPT" ]; then
    echo ""
    echo "Running POPE metrics evaluation..."

    # Use the merged test file with category field for evaluation
    # (e.g., coco_test.jsonl, aokvqa_test.jsonl, gqa_test.jsonl)
    QUESTION_FILE_WITH_CATEGORY="${DATA_DIR}/pope/${DATASET}_test.jsonl"

    # Merge all answer files for unified evaluation
    MERGED_ANSWER_FILE="${OUTPUT_DIR}/answers_merged.jsonl"
    > "$MERGED_ANSWER_FILE"
    for QUESTION_FILE in "${QUESTION_FILES[@]}"; do
        SPLIT=$(echo $QUESTION_FILE | sed 's/.*_pope_//' | sed 's/.json//')
        cat "${OUTPUT_DIR}/answers_${SPLIT}.jsonl" >> "$MERGED_ANSWER_FILE"
    done

    echo "Using question file with category: $QUESTION_FILE_WITH_CATEGORY"
    echo "Merged answer file: $MERGED_ANSWER_FILE"

    python "$EVAL_SCRIPT" \
        --annotation-dir "$POPE_DIR" \
        --question-file "$QUESTION_FILE_WITH_CATEGORY" \
        --result-file "$MERGED_ANSWER_FILE"
fi
