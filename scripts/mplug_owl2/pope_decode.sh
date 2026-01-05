#!/bin/bash
# mPLUG-Owl2 POPE evaluation with decoding strategies
# Usage: bash scripts/mplug_owl2/pope_decode.sh --decode pai --dataset coco
#        bash scripts/mplug_owl2/pope_decode.sh --decode vista --dataset coco --vsv --vsv-lambda 0.1

# Activate conda environment
source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

# Default arguments
DECODE="greedy"
DATASET="coco"
TOKEN=65  # mPLUG-Owl2 default visual tokens

# PAI parameters (Official ECCV 2024 Section 5.1)
ALPHA=0.5
GAMMA=1.1
USE_CFG="--pai-use-cfg"

# VISTA parameters (Official ICML 2025 - LLaVA POPE uses lambda=0.01)
USE_VSV=""
VSV_LAMBDA=0.01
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

# DAMO parameters (Official ICLR 2025 hyperparameters - Table 6 mPLUG-Owl2 POPE)
DAMO_ALPHA=0.7
DAMO_BETA1=0.40
DAMO_BETA2=0.60
DAMO_TAU=-0.30
DAMO_START_LAYER=1

# VCD parameters (Official CVPR 2024 Section 4.1)
VCD_ALPHA=1.0
VCD_BETA=0.1
VCD_NOISE_STEP=999  # POPE uses 999
VCD_GAMMA=0.1

# FFN Weaken parameters (based on LLaVA ablation - may need tuning for mPLUG-Owl2)
FFN_WEAKEN_LAYER=18
FFN_WEAKEN_STRENGTH=0.6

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
        # VCD options (Official CVPR 2024 Section 4.1)
        --vcd-alpha)            VCD_ALPHA="$2"; shift 2 ;;
        --vcd-beta)             VCD_BETA="$2"; shift 2 ;;
        --vcd-noise-step)       VCD_NOISE_STEP="$2"; shift 2 ;;
        --vcd-gamma)            VCD_GAMMA="$2"; shift 2 ;;
        # FFN Weaken options
        --ffn-weaken-layer)     FFN_WEAKEN_LAYER="$2"; shift 2 ;;
        --ffn-weaken-strength)  FFN_WEAKEN_STRENGTH="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 --decode <greedy|pai|vista|vti|damo|vcd|ffn_weaken> --dataset <gqa|coco|aokvqa>"
            echo ""
            echo "PAI options (Official ECCV 2024 Section 5.1):"
            echo "  --alpha       Attention amplification (default: 0.5)"
            echo "  --cfg         Enable CFG (default: enabled)"
            echo "  --gamma       CFG guidance scale (default: 1.1)"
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
            echo "DAMO options (Official ICLR 2025 - Table 6 mPLUG-Owl2 POPE):"
            echo "  --damo-alpha            Soft weight exponential decay (default: 0.7)"
            echo "  --damo-beta1            Weight for current hidden (default: 0.40)"
            echo "  --damo-beta2            Weight for aggregated hidden (default: 0.60)"
            echo "  --damo-tau              Cosine similarity threshold (default: -0.30)"
            echo "  --damo-start-layer      Start layer for correction (default: 1)"
            echo ""
            echo "VCD options (Official CVPR 2024 Section 4.1):"
            echo "  --vcd-alpha             Contrastive weight α (default: 1.0)"
            echo "  --vcd-beta              Plausibility threshold β (default: 0.1)"
            echo "  --vcd-noise-step        Diffusion noise steps (default: 999 for POPE)"
            echo "  --vcd-gamma             Noise level γ (default: 0.1)"
            echo ""
            echo "FFN Weaken options (based on LLaVA ablation):"
            echo "  --ffn-weaken-layer      Target layer (default: 18)"
            echo "  --ffn-weaken-strength   Weakening strength (default: 0.6)"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# GPU setup (default: 8 GPUs)
gpu_list="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

# Paths - Local model and data
MODEL="${MODEL:-/share/project/guoyichen/models/mplug-owl2-llama2-7b}"
DATA_DIR="${DATA_DIR:-/share/project/guoyichen/eval}"

# Dataset paths (same structure as LLaVA)
case $DATASET in
    coco)   QUESTION_FILE="${DATA_DIR}/pope/coco_test.jsonl"; IMAGE_DIR="${DATA_DIR}/pope/val2014"; ANNO_DIR="${DATA_DIR}/pope/coco" ;;
    gqa)    QUESTION_FILE="${DATA_DIR}/pope/gqa_test.jsonl"; IMAGE_DIR="${DATA_DIR}/gqa/data/images"; ANNO_DIR="${DATA_DIR}/pope/gqa" ;;
    aokvqa) QUESTION_FILE="${DATA_DIR}/pope/aokvqa_test.jsonl"; IMAGE_DIR="${DATA_DIR}/pope/val2014"; ANNO_DIR="${DATA_DIR}/pope/aokvqa" ;;
    *)      echo "Unknown dataset: $DATASET"; exit 1 ;;
esac

# Output directory (use basename to avoid path issues)
MODEL_NAME=$(basename "$MODEL")
OUTPUT_DIR="./results/mplug_owl2/pope/${MODEL_NAME}/${DATASET}/${DECODE}"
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
    vcd)
        DECODE_ARGS="--vcd-alpha $VCD_ALPHA --vcd-beta $VCD_BETA --vcd-noise-step $VCD_NOISE_STEP --vcd-gamma $VCD_GAMMA"
        ;;
    ffn_weaken)
        DECODE_ARGS="--ffn-weaken-layer $FFN_WEAKEN_LAYER --ffn-weaken-strength $FFN_WEAKEN_STRENGTH"
        ;;
esac

# Set temperature (VCD uses 1.0 per official paper, others use 0)
if [ "$DECODE" == "vcd" ]; then
    TEMPERATURE=1
else
    TEMPERATURE=0
fi

echo "========================================"
echo "mPLUG-Owl2 POPE Evaluation"
echo "========================================"
echo "Model:    $MODEL"
echo "Dataset:  $DATASET"
echo "Decode:   $DECODE"
echo "Temp:     $TEMPERATURE"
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
        --temperature $TEMPERATURE \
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
