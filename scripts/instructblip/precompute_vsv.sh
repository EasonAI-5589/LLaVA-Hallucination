#!/bin/bash

# Pre-compute Visual Steering Vector (VSV) for InstructBLIP VISTA
#
# This script pre-computes VSV from demo images, enabling ~2x faster VISTA inference.
#
# Usage:
#   bash scripts/instructblip/precompute_vsv.sh
#
# The pre-computed VSV can then be used with:
#   bash scripts/instructblip/pope.sh --decode vista --vsv --vsv-precomputed results/instructblip/vsv_precomputed.pt

set -e

# Configuration
MODEL_TYPE="${MODEL_TYPE:-vicuna7b}"
DATA_DIR="${DATA_DIR:-/share/project/guoyichen/eval}"
NUM_DEMOS="${NUM_DEMOS:-50}"

# Use COCO val2014 as demo images (same as POPE evaluation)
DEMO_IMAGE_FOLDER="${DATA_DIR}/pope/val2014"

# Output directory
PROJECT_DIR=$(dirname $(dirname $(dirname $(realpath $0))))
OUTPUT_DIR="${PROJECT_DIR}/results/instructblip/${MODEL_TYPE}"
mkdir -p "$OUTPUT_DIR"

OUTPUT_FILE="${OUTPUT_DIR}/vsv_precomputed.pt"

echo "======================================"
echo "Pre-computing VSV for InstructBLIP VISTA"
echo "======================================"
echo "Model Type: $MODEL_TYPE"
echo "Demo Images: $DEMO_IMAGE_FOLDER"
echo "Num Demos: $NUM_DEMOS"
echo "Output: $OUTPUT_FILE"
echo "======================================"

# Check if demo images exist
if [ ! -d "$DEMO_IMAGE_FOLDER" ]; then
    echo "ERROR: Demo image folder not found: $DEMO_IMAGE_FOLDER"
    echo "Please download COCO val2014 images first."
    exit 1
fi

# Run pre-computation
python -m instructblip.decode.vista_precompute \
    --model-type "$MODEL_TYPE" \
    --demo-image-folder "$DEMO_IMAGE_FOLDER" \
    --output-file "$OUTPUT_FILE" \
    --num-demos "$NUM_DEMOS" \
    --precision fp16

echo ""
echo "======================================"
echo "VSV pre-computation complete!"
echo "Output saved to: $OUTPUT_FILE"
echo ""
echo "To use pre-computed VSV for faster VISTA evaluation:"
echo "  bash scripts/instructblip/pope.sh --decode vista --vsv --vsv-precomputed $OUTPUT_FILE"
echo "======================================"
