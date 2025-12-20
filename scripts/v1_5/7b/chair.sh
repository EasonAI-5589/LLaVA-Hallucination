#!/bin/bash

# CHAIR Evaluation Script for LLaVA-1.5-7B
#
# Usage:
#   bash scripts/v1_5/7b/chair.sh [OPTIONS]
#
# Examples:
#   # Greedy baseline
#   bash scripts/v1_5/7b/chair.sh --decode greedy
#
#   # PAI
#   bash scripts/v1_5/7b/chair.sh --decode pai --alpha 0.2
#
#   # VISTA
#   bash scripts/v1_5/7b/chair.sh --decode vista --vsv --vsv-lambda 0.1
#
#   # VTI
#   bash scripts/v1_5/7b/chair.sh --decode vti --alpha-visual 0.9 --alpha-textual 0.9
#
#   # OPERA (requires modified transformers)
#   bash scripts/v1_5/7b/chair.sh --decode opera --opera-scale-factor 50

set -e

# Default paths - modify these for your environment
MODEL_PATH="${MODEL_PATH:-/mnt/bn/bes-mllm-shared/checkpoint/LLaVA/llava-v1.5-7b}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/mnt/bn/bes-mllm-shared/data/LLaVA/LLaVA-Eval/pope/val2014}"
COCO_ANNOTATION="${COCO_ANNOTATION:-/mnt/bn/bes-mllm-shared/data/LLaVA/LLaVA-Eval/pope/annotations}"
OUTPUT_DIR="${OUTPUT_DIR:-./playground/data/eval/chair}"
CHAIR_CACHE="${CHAIR_CACHE:-./chair.pkl}"

# Default parameters
DECODE="greedy"
SUBSET_SIZE=500
SEED=1994
MAX_NEW_TOKENS=512
TEMPERATURE=0.0
NUM_BEAMS=1
CONV_MODE="vicuna_v1"
QUESTION="Please describe this image in detail."

# PAI parameters
PAI_ALPHA=0.2
PAI_CFG=false
PAI_GAMMA=2.0

# VISTA parameters
VISTA_VSV=false
VISTA_VSV_LAMBDA=0.1
VISTA_SLA=false
VISTA_SLA_ALPHA=0.3

# VTI parameters
VTI_VISUAL=true
VTI_TEXTUAL=true
VTI_ALPHA_VISUAL=0.9
VTI_ALPHA_TEXTUAL=0.9

# OPERA parameters
OPERA_SCALE_FACTOR=50
OPERA_THRESHOLD=15
OPERA_NUM_ATTN_CANDIDATES=5
OPERA_NUM_BEAMS=5

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model-path) MODEL_PATH="$2"; shift 2 ;;
        --image-folder) IMAGE_FOLDER="$2"; shift 2 ;;
        --coco-annotation) COCO_ANNOTATION="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --decode) DECODE="$2"; shift 2 ;;
        --subset-size) SUBSET_SIZE="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
        --temperature) TEMPERATURE="$2"; shift 2 ;;
        --num-beams) NUM_BEAMS="$2"; shift 2 ;;
        --question) QUESTION="$2"; shift 2 ;;
        # PAI
        --alpha) PAI_ALPHA="$2"; shift 2 ;;
        --cfg) PAI_CFG=true; shift ;;
        --gamma) PAI_GAMMA="$2"; shift 2 ;;
        # VISTA
        --vsv) VISTA_VSV=true; shift ;;
        --vsv-lambda) VISTA_VSV_LAMBDA="$2"; shift 2 ;;
        --sla) VISTA_SLA=true; shift ;;
        --sla-alpha) VISTA_SLA_ALPHA="$2"; shift 2 ;;
        # VTI
        --no-vti-visual) VTI_VISUAL=false; shift ;;
        --no-vti-textual) VTI_TEXTUAL=false; shift ;;
        --alpha-visual) VTI_ALPHA_VISUAL="$2"; shift 2 ;;
        --alpha-textual) VTI_ALPHA_TEXTUAL="$2"; shift 2 ;;
        # OPERA
        --opera-scale-factor) OPERA_SCALE_FACTOR="$2"; shift 2 ;;
        --opera-threshold) OPERA_THRESHOLD="$2"; shift 2 ;;
        --opera-num-attn-candidates) OPERA_NUM_ATTN_CANDIDATES="$2"; shift 2 ;;
        --opera-num-beams) OPERA_NUM_BEAMS="$2"; shift 2 ;;
        --help)
            echo "CHAIR Evaluation Script"
            echo ""
            echo "Usage: bash scripts/v1_5/7b/chair.sh [OPTIONS]"
            echo ""
            echo "Common options:"
            echo "  --model-path PATH       Model path (default: liuhaotian/llava-v1.5-7b)"
            echo "  --image-folder PATH     COCO val2014 images path"
            echo "  --coco-annotation PATH  COCO annotations path"
            echo "  --output-dir PATH       Output directory"
            echo "  --decode METHOD         Decoding: greedy, pai, vista, vti, opera"
            echo "  --subset-size N         Number of images (default: 500)"
            echo "  --seed N                Random seed (default: 1994)"
            echo ""
            echo "PAI options:"
            echo "  --alpha FLOAT           Attention amplification (default: 0.2)"
            echo "  --cfg                   Enable CFG"
            echo "  --gamma FLOAT           CFG guidance scale (default: 2.0)"
            echo ""
            echo "VISTA options:"
            echo "  --vsv                   Enable Visual Steering Vector"
            echo "  --vsv-lambda FLOAT      VSV strength (default: 0.1)"
            echo "  --sla                   Enable Self-Logits Augmentation"
            echo "  --sla-alpha FLOAT       SLA mix weight (default: 0.3)"
            echo ""
            echo "VTI options:"
            echo "  --no-vti-visual         Disable Visual direction"
            echo "  --no-vti-textual        Disable Textual direction"
            echo "  --alpha-visual FLOAT    Visual strength (default: 0.9)"
            echo "  --alpha-textual FLOAT   Textual strength (default: 0.9)"
            echo ""
            echo "OPERA options:"
            echo "  --opera-scale-factor FLOAT    Scale factor (default: 50)"
            echo "  --opera-threshold INT         Threshold (default: 15)"
            echo "  --opera-num-attn-candidates N Candidates (default: 5)"
            echo "  --opera-num-beams N           Beams (default: 5)"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Build output filename
case $DECODE in
    greedy)
        OUTPUT_NAME="llava-1.5-7b_greedy_seed${SEED}"
        ;;
    pai)
        OUTPUT_NAME="llava-1.5-7b_pai_alpha${PAI_ALPHA}"
        if [ "$PAI_CFG" = true ]; then
            OUTPUT_NAME="${OUTPUT_NAME}_cfg_gamma${PAI_GAMMA}"
        fi
        OUTPUT_NAME="${OUTPUT_NAME}_seed${SEED}"
        ;;
    vista)
        OUTPUT_NAME="llava-1.5-7b_vista"
        if [ "$VISTA_VSV" = true ]; then
            OUTPUT_NAME="${OUTPUT_NAME}_vsv${VISTA_VSV_LAMBDA}"
        fi
        if [ "$VISTA_SLA" = true ]; then
            OUTPUT_NAME="${OUTPUT_NAME}_sla${VISTA_SLA_ALPHA}"
        fi
        OUTPUT_NAME="${OUTPUT_NAME}_seed${SEED}"
        ;;
    vti)
        OUTPUT_NAME="llava-1.5-7b_vti_v${VTI_ALPHA_VISUAL}_t${VTI_ALPHA_TEXTUAL}_seed${SEED}"
        ;;
    opera)
        OUTPUT_NAME="llava-1.5-7b_opera_scale${OPERA_SCALE_FACTOR}_th${OPERA_THRESHOLD}_seed${SEED}"
        ;;
    *)
        OUTPUT_NAME="llava-1.5-7b_${DECODE}_seed${SEED}"
        ;;
esac

ANSWERS_FILE="${OUTPUT_DIR}/${OUTPUT_NAME}.jsonl"
RESULTS_FILE="${OUTPUT_DIR}/${OUTPUT_NAME}_results.json"

echo "=========================================="
echo "CHAIR Evaluation: ${DECODE}"
echo "=========================================="
echo "Model: ${MODEL_PATH}"
echo "Output: ${ANSWERS_FILE}"
echo ""

# Build command
CMD="python -m llava.eval.model_chair \
    --model-path ${MODEL_PATH} \
    --image-folder ${IMAGE_FOLDER} \
    --answers-file ${ANSWERS_FILE} \
    --question \"${QUESTION}\" \
    --decode ${DECODE} \
    --subset-size ${SUBSET_SIZE} \
    --seed ${SEED} \
    --max_new_tokens ${MAX_NEW_TOKENS} \
    --temperature ${TEMPERATURE} \
    --num_beams ${NUM_BEAMS} \
    --conv-mode ${CONV_MODE}"

# Add decode-specific arguments
case $DECODE in
    pai)
        CMD="$CMD --pai-alpha ${PAI_ALPHA}"
        if [ "$PAI_CFG" = true ]; then
            CMD="$CMD --pai-use-cfg --pai-gamma ${PAI_GAMMA}"
        fi
        ;;
    vista)
        if [ "$VISTA_VSV" = true ]; then
            CMD="$CMD --vista-vsv --vista-vsv-lambda ${VISTA_VSV_LAMBDA}"
        fi
        if [ "$VISTA_SLA" = true ]; then
            CMD="$CMD --vista-sla --vista-sla-alpha ${VISTA_SLA_ALPHA}"
        fi
        ;;
    vti)
        if [ "$VTI_VISUAL" = true ]; then
            CMD="$CMD --vti-visual"
        fi
        if [ "$VTI_TEXTUAL" = true ]; then
            CMD="$CMD --vti-textual"
        fi
        CMD="$CMD --vti-alpha-visual ${VTI_ALPHA_VISUAL} --vti-alpha-textual ${VTI_ALPHA_TEXTUAL}"
        ;;
    opera)
        CMD="$CMD --opera-scale-factor ${OPERA_SCALE_FACTOR}"
        CMD="$CMD --opera-threshold ${OPERA_THRESHOLD}"
        CMD="$CMD --opera-num-attn-candidates ${OPERA_NUM_ATTN_CANDIDATES}"
        CMD="$CMD --opera-num-beams ${OPERA_NUM_BEAMS}"
        ;;
esac

# Step 1: Generate captions
echo "Step 1: Generating captions..."
eval $CMD

# Step 2: Evaluate CHAIR metrics
echo ""
echo "Step 2: Evaluating CHAIR metrics..."
python -m llava.eval.chair_eval \
    --cap_file "${ANSWERS_FILE}" \
    --image_id_key "image_id" \
    --caption_key "caption" \
    --coco_path "${COCO_ANNOTATION}" \
    --cache "${CHAIR_CACHE}" \
    --save_path "${RESULTS_FILE}"

echo ""
echo "=========================================="
echo "CHAIR Evaluation Complete!"
echo "Captions: ${ANSWERS_FILE}"
echo "Results: ${RESULTS_FILE}"
echo "=========================================="
