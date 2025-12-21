#!/bin/bash
# mPLUG-Owl2 POPE evaluation with decoding strategies
# Usage: bash scripts/mplug_owl2/pope_decode.sh --decode pai --dataset coco
#        bash scripts/mplug_owl2/pope_decode.sh --decode vista --dataset coco --vsv --vsv-lambda 0.1

# Default arguments
DECODE="greedy"
DATASET="coco"
TOKEN=65  # mPLUG-Owl2 default visual tokens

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

# DAMO parameters (Official ICLR 2025 hyperparameters - Table 6 LLaVA POPE)
DAMO_ALPHA=0.7        # Soft weight exponential decay
DAMO_BETA1=0.20       # Weight for current hidden states
DAMO_BETA2=0.40       # Weight for aggregated hidden states
DAMO_TAU=-0.30        # Cosine similarity threshold (can be negative!)
DAMO_START_LAYER=1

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
        # DAMO options (Official ICLR 2025 hyperparameters - Table 6)
        --damo-alpha)           DAMO_ALPHA="$2"; shift 2 ;;
        --damo-beta1)           DAMO_BETA1="$2"; shift 2 ;;
        --damo-beta2)           DAMO_BETA2="$2"; shift 2 ;;
        --damo-tau)             DAMO_TAU="$2"; shift 2 ;;
        --damo-start-layer)     DAMO_START_LAYER="$2"; shift 2 ;;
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
            echo ""
            echo "VTI options:"
            echo "  --alpha-visual     Visual direction strength (default: 0.9)"
            echo "  --alpha-textual    Textual direction strength (default: 0.9)"
            echo ""
            echo "DAMO options (Official ICLR 2025 - Table 6 LLaVA POPE):"
            echo "  --damo-alpha            Soft weight exponential decay (default: 0.7)"
            echo "  --damo-beta1            Weight for current hidden (default: 0.20)"
            echo "  --damo-beta2            Weight for aggregated hidden (default: 0.40)"
            echo "  --damo-tau              Cosine similarity threshold (default: -0.30)"
            echo "  --damo-start-layer      Start layer for correction (default: 1)"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# GPU setup (default: 8 GPUs)
gpu_list="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

# Paths - Uses HuggingFace model by default
MODEL="${MODEL:-MAGAer13/mplug-owl2-llama2-7b}"
DATA_DIR="${DATA_DIR:-/mnt/bn/bes-mllm-shared/data/LLaVA/LLaVA-Eval}"

# Dataset paths (same structure as LLaVA)
case $DATASET in
    coco)   QUESTION_FILE="${DATA_DIR}/pope/coco_test.jsonl"; IMAGE_DIR="${DATA_DIR}/pope/val2014"; ANNO_DIR="${DATA_DIR}/pope/coco" ;;
    gqa)    QUESTION_FILE="${DATA_DIR}/pope/gqa_test.jsonl"; IMAGE_DIR="${DATA_DIR}/gqa/data/images"; ANNO_DIR="${DATA_DIR}/pope/gqa" ;;
    aokvqa) QUESTION_FILE="${DATA_DIR}/pope/aokvqa_test.jsonl"; IMAGE_DIR="${DATA_DIR}/pope/val2014"; ANNO_DIR="${DATA_DIR}/pope/aokvqa" ;;
    *)      echo "Unknown dataset: $DATASET"; exit 1 ;;
esac

# Output directory
OUTPUT_DIR="./playground/data/eval/pope/answers/${MODEL}/${DATASET}/${DECODE}"
mkdir -p "$OUTPUT_DIR"

# Build decode-specific arguments
DECODE_ARGS=""
case $DECODE in
    pai)
        DECODE_ARGS="--pai-alpha $ALPHA $USE_CFG --pai-gamma $GAMMA"
        ;;
    vista)
        DECODE_ARGS="$USE_VSV --vista-vsv-lambda $VSV_LAMBDA $USE_SLA --vista-sla-layers $SLA_LAYERS --vista-sla-alpha $SLA_ALPHA"
        ;;
    vti)
        VTI_DIR_ARG=""
        [[ -n "$VTI_DATA_DIR" ]] && VTI_DIR_ARG="--vti-data-dir $VTI_DATA_DIR"
        DECODE_ARGS="$USE_VTI_VISUAL $USE_VTI_TEXTUAL --vti-alpha-visual $ALPHA_VISUAL --vti-alpha-textual $ALPHA_TEXTUAL --vti-num-demos $NUM_DEMOS $VTI_DIR_ARG"
        ;;
    damo)
        DECODE_ARGS="--damo-alpha $DAMO_ALPHA --damo-beta1 $DAMO_BETA1 --damo-beta2 $DAMO_BETA2 --damo-tau $DAMO_TAU --damo-start-layer $DAMO_START_LAYER"
        ;;
esac

echo "========================================"
echo "mPLUG-Owl2 POPE Evaluation"
echo "========================================"
echo "Model:    $MODEL"
echo "Dataset:  $DATASET"
echo "Decode:   $DECODE"
echo "GPUs:     ${#GPULIST[@]} ($gpu_list)"
echo "Output:   $OUTPUT_DIR"
echo "========================================"

# Run evaluation in parallel
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m mplug_owl2.evaluate.model_vqa_loader \
        --model-path "${MODEL}" \
        --question-file "$QUESTION_FILE" \
        --image-folder "$IMAGE_DIR" \
        --answers-file "${OUTPUT_DIR}/${CHUNKS}_${IDX}.jsonl" \
        --num-chunks $CHUNKS \
        --chunk-idx $IDX \
        --temperature 0 \
        --conv-mode mplug_owl2 \
        --decode $DECODE \
        --visual_token_num $TOKEN \
        $DECODE_ARGS &
done

wait

# Merge chunks
echo "[INFO] Merging chunks..."
output_file="${OUTPUT_DIR}/merge.jsonl"
> "$output_file"
for IDX in $(seq 0 $((CHUNKS-1))); do
    cat "${OUTPUT_DIR}/${CHUNKS}_${IDX}.jsonl" >> "$output_file"
done

echo "[INFO] Results saved to: $output_file"

# Run POPE evaluation
echo "[INFO] Running POPE metrics calculation..."
python llava/eval/eval_pope.py \
    --annotation-dir "${ANNO_DIR}" \
    --question-file "$QUESTION_FILE" \
    --result-file "$output_file"
