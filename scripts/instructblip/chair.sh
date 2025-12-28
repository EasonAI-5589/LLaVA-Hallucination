#!/bin/bash

# InstructBLIP CHAIR Evaluation Script
# Usage: bash scripts/instructblip/chair.sh [--decode greedy|pai|vista|vcd|damo]

set -e

# Default values
MODEL_TYPE="vicuna7b"
SUBSET_SIZE=500
SEED=42
NUM_BEAMS=5
DECODE="greedy"

# VISTA parameters
VSV_PRECOMPUTED=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model-type)
            MODEL_TYPE="$2"
            shift 2
            ;;
        --subset-size)
            SUBSET_SIZE="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --num-beams)
            NUM_BEAMS="$2"
            shift 2
            ;;
        --decode)
            DECODE="$2"
            shift 2
            ;;
        --vsv-precomputed)
            VSV_PRECOMPUTED="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Paths
PROJECT_DIR=$(dirname $(dirname $(dirname $(realpath $0))))
IMAGE_FOLDER="/share/project/guoyichen/eval/pope/val2014"
OUTPUT_DIR="${PROJECT_DIR}/results/instructblip/${MODEL_TYPE}/chair"

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Set output file and args based on decode method
# Note: PAI/VCD/VISTA require num_beams=1, only greedy/damo can use beam search
case $DECODE in
    greedy)
        ANSWER_FILE="${OUTPUT_DIR}/captions_greedy.jsonl"
        DECODE_ARGS=""
        # Greedy can use beam search
        ;;
    pai)
        ANSWER_FILE="${OUTPUT_DIR}/captions_pai.jsonl"
        DECODE_ARGS="--decode pai --pai-alpha 0.2 --pai-gamma 1.1"
        NUM_BEAMS=1  # PAI requires greedy decoding
        ;;
    vista)
        ANSWER_FILE="${OUTPUT_DIR}/captions_vista.jsonl"
        # vsv_lambda=0.17 for CHAIR per VISTA paper
        if [ -n "$VSV_PRECOMPUTED" ]; then
            DECODE_ARGS="--decode vista --vsv --vsv-lambda 0.17 --sla --sla-alpha 0.3 --vsv-precomputed $VSV_PRECOMPUTED"
            echo "[INFO] FAST MODE: Using pre-computed VSV from $VSV_PRECOMPUTED"
        else
            DECODE_ARGS="--decode vista --vsv --vsv-lambda 0.17 --sla --sla-alpha 0.3"
        fi
        NUM_BEAMS=1  # VISTA requires greedy decoding
        ;;
    vcd)
        ANSWER_FILE="${OUTPUT_DIR}/captions_vcd.jsonl"
        DECODE_ARGS="--decode vcd --vcd-alpha 1.0 --vcd-beta 0.1 --vcd-noise-step 500"
        NUM_BEAMS=1  # VCD requires greedy decoding
        ;;
    damo)
        ANSWER_FILE="${OUTPUT_DIR}/captions_damo.jsonl"
        DECODE_ARGS="--decode damo --damo-alpha 0.7 --damo-beta1 0.20 --damo-beta2 0.40 --damo-tau -0.30"
        # DAMO can use beam search
        ;;
    *)
        echo "Unknown decode method: $DECODE"
        exit 1
        ;;
esac

echo "======================================"
echo "InstructBLIP CHAIR Evaluation"
echo "======================================"
echo "Model Type: $MODEL_TYPE"
echo "Image Folder: $IMAGE_FOLDER"
echo "Subset Size: $SUBSET_SIZE"
echo "Seed: $SEED"
echo "Num Beams: $NUM_BEAMS"
echo "Decode Method: $DECODE"
echo "Output: $ANSWER_FILE"
echo "======================================"

# Run caption generation
python -m instructblip.evaluate.model_chair \
    --model-type "$MODEL_TYPE" \
    --image-folder "$IMAGE_FOLDER" \
    --answers-file "$ANSWER_FILE" \
    --subset-size "$SUBSET_SIZE" \
    --seed "$SEED" \
    --num-beams "$NUM_BEAMS" \
    --max-new-tokens 256 \
    --min-new-tokens 1 \
    --temperature 1.0 \
    $DECODE_ARGS

echo ""
echo "======================================"
echo "Caption generation completed!"
echo "Results saved to: $ANSWER_FILE"
echo "======================================"

# Run CHAIR evaluation script
CHAIR_SCRIPT="${PROJECT_DIR}/llava/eval/chair_eval.py"
COCO_ANNOTATION_PATH="/share/project/guoyichen/eval/coco/annotations"
CHAIR_CACHE="${PROJECT_DIR}/results/chair_cache.pkl"

if [ -f "$CHAIR_SCRIPT" ]; then
    echo ""
    echo "Running CHAIR metrics evaluation..."
    python "$CHAIR_SCRIPT" \
        --cap_file "$ANSWER_FILE" \
        --image_id_key "image_id" \
        --caption_key "caption" \
        --coco_path "$COCO_ANNOTATION_PATH" \
        --cache "$CHAIR_CACHE"
else
    echo ""
    echo "[INFO] CHAIR evaluation script not found: $CHAIR_SCRIPT"
fi
