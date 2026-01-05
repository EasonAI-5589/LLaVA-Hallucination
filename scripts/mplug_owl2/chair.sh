#!/bin/bash
# mPLUG-Owl2 CHAIR evaluation with decoding strategies
# Usage: bash scripts/mplug_owl2/chair.sh --decode greedy
#        bash scripts/mplug_owl2/chair.sh --decode pai  # uses official alpha=0.5, gamma=1.1, cfg
#        bash scripts/mplug_owl2/chair.sh --decode vista --vsv --vsv-lambda 0.1
#        bash scripts/mplug_owl2/chair.sh --decode ffn_weaken --ffn-weaken-layer 17 --ffn-weaken-strength 0.02

# Activate conda environment
source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

# Default arguments
DECODE="greedy"
TOKEN=65  # mPLUG-Owl2 default visual tokens
SUBSET_SIZE=500
SEED=1994

# PAI parameters (Official ECCV 2024 Section 5.1)
ALPHA=0.5
GAMMA=1.1
USE_CFG="--pai-use-cfg"

# VISTA parameters (Official ICML 2025 - CHAIR uses higher lambda than POPE)
USE_VSV=""
VSV_LAMBDA=0.17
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

# DAMO parameters (Official ICLR 2025 hyperparameters - Table 6 mPLUG-Owl2 MME)
# Note: CHAIR is open-ended generation like MME, so using MME settings
DAMO_ALPHA=0.7        # Soft weight exponential decay
DAMO_BETA1=0.60       # Weight for current hidden states
DAMO_BETA2=0.80       # Weight for aggregated hidden states
DAMO_TAU=-0.30        # Cosine similarity threshold (can be negative!)
DAMO_START_LAYER=1

# VCD parameters (Official CVPR 2024 Section 4.1 & Appendix A)
VCD_ALPHA=1.0
VCD_BETA=0.1
VCD_NOISE_STEP=500  # CHAIR uses 500 (Appendix A)
VCD_GAMMA=0.1

# FFN Weaken parameters (based on mPLUG-Owl2 MME grid search - optimal: Layer=17, Strength=0.02)
FFN_WEAKEN_LAYER=17
FFN_WEAKEN_STRENGTH=0.02

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --decode)     DECODE="$2"; shift 2 ;;
        --token)      TOKEN="$2"; shift 2 ;;
        --subset)     SUBSET_SIZE="$2"; shift 2 ;;
        --seed)       SEED="$2"; shift 2 ;;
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
            echo "Usage: $0 --decode <greedy|pai|vista|vti|damo|vcd|ffn_weaken>"
            echo ""
            echo "General options:"
            echo "  --subset      Number of images to evaluate (default: 500)"
            echo "  --seed        Random seed (default: 1994)"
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
            echo "DAMO options (Official ICLR 2025 - Table 6 mPLUG-Owl2 MME):"
            echo "  --damo-alpha            Soft weight exponential decay (default: 0.7)"
            echo "  --damo-beta1            Weight for current hidden (default: 0.60)"
            echo "  --damo-beta2            Weight for aggregated hidden (default: 0.80)"
            echo "  --damo-tau              Cosine similarity threshold (default: -0.30)"
            echo "  --damo-start-layer      Start layer for correction (default: 1)"
            echo ""
            echo "VCD options (Official CVPR 2024 Section 4.1 & Appendix A):"
            echo "  --vcd-alpha             Contrastive weight α (default: 1.0)"
            echo "  --vcd-beta              Plausibility threshold β (default: 0.1)"
            echo "  --vcd-noise-step        Diffusion noise steps (default: 500 for CHAIR)"
            echo "  --vcd-gamma             Noise level γ (default: 0.1)"
            echo ""
            echo "FFN Weaken options (mPLUG-Owl2 MME grid search optimal):"
            echo "  --ffn-weaken-layer      Target layer (default: 17)"
            echo "  --ffn-weaken-strength   Weakening strength (default: 0.02)"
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
IMAGE_DIR="${DATA_DIR}/pope/val2014"
COCO_ANNOTATION="${DATA_DIR}/coco/annotations"
CHAIR_CACHE="./results/chair_cache.pkl"

# Output directory (use basename to avoid path issues)
MODEL_NAME=$(basename "$MODEL")
OUTPUT_DIR="./results/mplug_owl2/chair/${MODEL_NAME}/${DECODE}"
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
echo "mPLUG-Owl2 CHAIR Evaluation"
echo "========================================"
echo "Model:      $MODEL"
echo "Decode:     $DECODE"
echo "Temp:       $TEMPERATURE"
echo "Subset:     $SUBSET_SIZE images"
echo "GPUs:       ${#GPULIST[@]} ($gpu_list)"
echo "Output:     $OUTPUT_DIR"
echo "========================================"

# Run evaluation in parallel
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m mplug_owl2.evaluate.model_chair \
        --model-path "${MODEL}" \
        --image-folder "$IMAGE_DIR" \
        --answers-file "${OUTPUT_DIR}/${CHUNKS}_${IDX}.jsonl" \
        --num-chunks $CHUNKS \
        --chunk-idx $IDX \
        --subset-size $SUBSET_SIZE \
        --seed $SEED \
        --temperature $TEMPERATURE \
        --conv-mode mplug_owl2 \
        --decode $DECODE \
        --visual_token_num $TOKEN \
        $DECODE_ARGS &
done

wait

# Merge chunks
echo "[INFO] Merging chunks..."
output_file="${OUTPUT_DIR}/captions.jsonl"
> "$output_file"
for IDX in $(seq 0 $((CHUNKS-1))); do
    cat "${OUTPUT_DIR}/${CHUNKS}_${IDX}.jsonl" >> "$output_file"
done

echo "[INFO] Captions saved to: $output_file"

# Run CHAIR evaluation
echo "[INFO] Running CHAIR metrics calculation..."
RESULTS_FILE="${OUTPUT_DIR}/results.json"

python -m llava.eval.chair_eval \
    --cap_file "${output_file}" \
    --image_id_key "image_id" \
    --caption_key "caption" \
    --coco_path "${COCO_ANNOTATION}" \
    --cache "${CHAIR_CACHE}" \
    --save_path "${RESULTS_FILE}"

echo ""
echo "=========================================="
echo "CHAIR Evaluation Complete!"
echo "Captions: ${output_file}"
echo "Results: ${RESULTS_FILE}"
echo "=========================================="
