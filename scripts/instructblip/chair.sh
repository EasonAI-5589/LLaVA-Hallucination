#!/bin/bash

# InstructBLIP CHAIR Evaluation Script
# Usage: bash scripts/instructblip/chair.sh

set -e

# Default values
MODEL_TYPE="vicuna7b"
SUBSET_SIZE=500
SEED=42
NUM_BEAMS=5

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
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Paths
PROJECT_DIR=$(dirname $(dirname $(dirname $(realpath $0))))
IMAGE_FOLDER="/path/to/COCO/val2014"
OUTPUT_DIR="${PROJECT_DIR}/results/instructblip/${MODEL_TYPE}/chair"

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Output file
ANSWER_FILE="${OUTPUT_DIR}/captions_greedy.jsonl"

echo "======================================"
echo "InstructBLIP CHAIR Evaluation"
echo "======================================"
echo "Model Type: $MODEL_TYPE"
echo "Image Folder: $IMAGE_FOLDER"
echo "Subset Size: $SUBSET_SIZE"
echo "Seed: $SEED"
echo "Num Beams: $NUM_BEAMS"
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
    --temperature 1.0

echo ""
echo "======================================"
echo "Caption generation completed!"
echo "Results saved to: $ANSWER_FILE"
echo "======================================"

# Run CHAIR evaluation script if available
CHAIR_SCRIPT="${PROJECT_DIR}/llava/eval/eval_chair.py"
COCO_ANNOTATION="/path/to/COCO/annotations/instances_val2014.json"

if [ -f "$CHAIR_SCRIPT" ]; then
    echo ""
    echo "Running CHAIR metrics evaluation..."
    python "$CHAIR_SCRIPT" \
        --cap_file "$ANSWER_FILE" \
        --annotation_path "$COCO_ANNOTATION"
fi
