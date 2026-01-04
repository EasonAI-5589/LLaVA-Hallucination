#!/bin/bash

# CHAIR Evaluation Script for LLaVA-1.5-7B
# Supports multi-GPU parallel inference
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/chair.sh --decode greedy
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/v1_5/7b/chair.sh --decode pai  # uses official alpha=0.5, gamma=1.1, cfg
#   bash scripts/v1_5/7b/chair.sh --decode vti --alpha-visual 0.9 --alpha-textual 0.9

set -e

# Default paths
CKPT_DIR="/mnt/kai_ckp/model"
DATA_DIR="/mnt/kai_ckp/datasets/POPE"
CKPT="llava-v1.5-7b"
IMAGE_FOLDER="${DATA_DIR}/val2014"
COCO_ANNOTATION="/mnt/world_foundational_model/kai/LLaVA/annotations"
OUTPUT_DIR="./playground/data/eval/chair"
CHAIR_CACHE="./chair.pkl"
DEFAULT_COCO_DIR="${DATA_DIR}/pope"

# Default parameters
DECODE="greedy"
SUBSET_SIZE=500
SEED=1994
MAX_NEW_TOKENS=512
TEMPERATURE=0.0
NUM_BEAMS=1
CONV_MODE="vicuna_v1"
QUESTION="Please describe this image in detail."
TOKEN=576

# PAI parameters (Official ECCV 2024 Section 5.1)
PAI_ALPHA=0.5
PAI_CFG="--pai-use-cfg"
PAI_GAMMA=1.1

# VISTA parameters (Official ICML 2025 - CHAIR uses higher lambda than POPE)
VISTA_VSV=""
VISTA_VSV_LAMBDA=0.17
VISTA_SLA=""
VISTA_SLA_LAYERS="25,30"
VISTA_SLA_ALPHA=0.3

# VTI parameters
VTI_VISUAL="--vti-visual"
VTI_TEXTUAL="--vti-textual"
VTI_ALPHA_VISUAL=0.9
VTI_ALPHA_TEXTUAL=0.9
VTI_NUM_DEMOS=50
VTI_DATA_DIR=""

# OPERA parameters
OPERA_SCALE_FACTOR=50
OPERA_THRESHOLD=15
OPERA_NUM_ATTN_CANDIDATES=5
OPERA_NUM_BEAMS=5

# DAMO parameters (Official ICLR 2025 hyperparameters - Table 6 LLaVA MME)
# CHAIR is open-ended generation like MME, so we use MME parameters
DAMO_ALPHA=0.7        # Soft weight exponential decay
DAMO_BETA1=0.05       # Weight for current hidden states
DAMO_BETA2=0.20       # Weight for aggregated hidden states
DAMO_TAU=-0.30        # Cosine similarity threshold (can be negative!)
DAMO_START_LAYER=1

# VCD parameters (Official CVPR 2024 Highlight - Section 4.1/Appendix A)
VCD_ALPHA=1.0         # Contrastive decoding weight α
VCD_BETA=0.1          # Adaptive plausibility threshold β
VCD_NOISE_STEP=500    # Diffusion noise steps (500 for CHAIR, 999 for POPE)
VCD_GAMMA=0.1         # Noise level per step γ

# FFN Weaken parameters (Based on residual analysis report)
FFN_WEAKEN_LAYER=18                # Target layer for FFN weakening
FFN_WEAKEN_STRENGTH=0.5            # Weakening strength (0.5 = reduce by 50%)

# DCLA parameters (Dynamic Cross-Layer Aggregation)
DCLA_TAU=0.7                       # Cosine similarity threshold
DCLA_ALPHA=0.89                    # Mixing weight for current layer

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --decode) DECODE="$2"; shift 2 ;;
        --subset-size) SUBSET_SIZE="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
        --temperature) TEMPERATURE="$2"; shift 2 ;;
        --num-beams) NUM_BEAMS="$2"; shift 2 ;;
        --question) QUESTION="$2"; shift 2 ;;
        --token) TOKEN="$2"; shift 2 ;;
        # PAI
        --alpha) PAI_ALPHA="$2"; shift 2 ;;
        --cfg) PAI_CFG="--pai-use-cfg"; shift ;;
        --gamma) PAI_GAMMA="$2"; shift 2 ;;
        # VISTA
        --vsv) VISTA_VSV="--vista-vsv"; shift ;;
        --vsv-lambda) VISTA_VSV_LAMBDA="$2"; shift 2 ;;
        --sla) VISTA_SLA="--vista-sla"; shift ;;
        --sla-layers) VISTA_SLA_LAYERS="$2"; shift 2 ;;
        --sla-alpha) VISTA_SLA_ALPHA="$2"; shift 2 ;;
        # VTI
        --vti-visual) VTI_VISUAL="--vti-visual"; shift ;;
        --no-vti-visual) VTI_VISUAL="--no-vti-visual"; shift ;;
        --vti-textual) VTI_TEXTUAL="--vti-textual"; shift ;;
        --no-vti-textual) VTI_TEXTUAL="--no-vti-textual"; shift ;;
        --alpha-visual) VTI_ALPHA_VISUAL="$2"; shift 2 ;;
        --alpha-textual) VTI_ALPHA_TEXTUAL="$2"; shift 2 ;;
        --num-demos) VTI_NUM_DEMOS="$2"; shift 2 ;;
        --vti-data-dir) VTI_DATA_DIR="$2"; shift 2 ;;
        # OPERA
        --opera-scale-factor) OPERA_SCALE_FACTOR="$2"; shift 2 ;;
        --opera-threshold) OPERA_THRESHOLD="$2"; shift 2 ;;
        --opera-num-attn-candidates) OPERA_NUM_ATTN_CANDIDATES="$2"; shift 2 ;;
        --opera-num-beams) OPERA_NUM_BEAMS="$2"; shift 2 ;;
        # DAMO (Official ICLR 2025 hyperparameters - Table 6)
        --damo-alpha) DAMO_ALPHA="$2"; shift 2 ;;
        --damo-beta1) DAMO_BETA1="$2"; shift 2 ;;
        --damo-beta2) DAMO_BETA2="$2"; shift 2 ;;
        --damo-tau) DAMO_TAU="$2"; shift 2 ;;
        --damo-start-layer) DAMO_START_LAYER="$2"; shift 2 ;;
        # VCD (Official CVPR 2024 Highlight - Section 4.1)
        --vcd-alpha) VCD_ALPHA="$2"; shift 2 ;;
        --vcd-beta) VCD_BETA="$2"; shift 2 ;;
        --vcd-noise-step) VCD_NOISE_STEP="$2"; shift 2 ;;
        --vcd-gamma) VCD_GAMMA="$2"; shift 2 ;;
        # FFN Weaken (Based on residual analysis report)
        --ffn-weaken-layer) FFN_WEAKEN_LAYER="$2"; shift 2 ;;
        --ffn-weaken-strength) FFN_WEAKEN_STRENGTH="$2"; shift 2 ;;
        # DCLA (Dynamic Cross-Layer Aggregation)
        --dcla-tau) DCLA_TAU="$2"; shift 2 ;;
        --dcla-alpha) DCLA_ALPHA="$2"; shift 2 ;;
        --help|-h)
            echo "CHAIR Evaluation Script (Multi-GPU)"
            echo ""
            echo "Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 bash $0 [OPTIONS]"
            echo ""
            echo "Common options:"
            echo "  --decode METHOD         Decoding: greedy, pai, vista, vti, opera, damo, vcd"
            echo "  --subset-size N         Number of images (default: 500)"
            echo "  --seed N                Random seed (default: 1994)"
            echo ""
            echo "PAI options (Official ECCV 2024 Section 5.1):"
            echo "  --alpha FLOAT           Attention amplification (default: 0.5)"
            echo "  --cfg                   Enable CFG (default: enabled)"
            echo "  --gamma FLOAT           CFG guidance scale (default: 1.1)"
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
            echo ""
            echo "DAMO options (Official ICLR 2025 - Table 6 LLaVA MME):"
            echo "  --damo-alpha FLOAT           Soft weight exponential decay (default: 0.7)"
            echo "  --damo-beta1 FLOAT           Weight for current hidden (default: 0.05)"
            echo "  --damo-beta2 FLOAT           Weight for aggregated hidden (default: 0.20)"
            echo "  --damo-tau FLOAT             Cosine similarity threshold (default: -0.30)"
            echo "  --damo-start-layer INT       Start layer for correction (default: 1)"
            echo ""
            echo "VCD options (Official CVPR 2024 Highlight - Section 4.1):"
            echo "  --vcd-alpha FLOAT            Contrastive decoding weight α (default: 1.0)"
            echo "  --vcd-beta FLOAT             Adaptive plausibility threshold β (default: 0.1)"
            echo "  --vcd-noise-step INT         Diffusion noise steps (default: 500 for CHAIR)"
            echo "  --vcd-gamma FLOAT            Noise level per step γ (default: 0.1)"
            echo ""
            echo "FFN Weaken options (Based on residual analysis report):"
            echo "  --ffn-weaken-layer INT       Target layer for FFN weakening (default: 18)"
            echo "  --ffn-weaken-strength FLOAT  Weakening strength, 0.5 = reduce by 50% (default: 0.5)"
            echo ""
            echo "DCLA options (Dynamic Cross-Layer Aggregation):"
            echo "  --dcla-tau FLOAT             Cosine similarity threshold (default: 0.7)"
            echo "  --dcla-alpha FLOAT           Mixing weight for current layer (default: 0.89)"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# GPU setup (default: 8 GPUs)
gpu_list="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

# Output naming
PARAM="${DECODE}_vtn${TOKEN}"
if [ "$DECODE" == "pai" ]; then
    PARAM="${PARAM}_a${PAI_ALPHA}"
    [ -n "$PAI_CFG" ] && PARAM="${PARAM}_cfg_g${PAI_GAMMA}"
elif [ "$DECODE" == "vista" ]; then
    [ -n "$VISTA_VSV" ] && PARAM="${PARAM}_vsv${VISTA_VSV_LAMBDA}"
    [ -n "$VISTA_SLA" ] && PARAM="${PARAM}_sla${VISTA_SLA_ALPHA}"
elif [ "$DECODE" == "vti" ]; then
    PARAM="${PARAM}_av${VTI_ALPHA_VISUAL}_at${VTI_ALPHA_TEXTUAL}"
elif [ "$DECODE" == "opera" ]; then
    PARAM="${PARAM}_scale${OPERA_SCALE_FACTOR}_th${OPERA_THRESHOLD}"
elif [ "$DECODE" == "damo" ]; then
    PARAM="${PARAM}_a${DAMO_ALPHA}_b1${DAMO_BETA1}_b2${DAMO_BETA2}_t${DAMO_TAU}"
elif [ "$DECODE" == "vcd" ]; then
    PARAM="${PARAM}_a${VCD_ALPHA}_b${VCD_BETA}_n${VCD_NOISE_STEP}"
elif [ "$DECODE" == "ffn_weaken" ]; then
    PARAM="${PARAM}_l${FFN_WEAKEN_LAYER}_s${FFN_WEAKEN_STRENGTH}"
elif [ "$DECODE" == "dcla" ]; then
    PARAM="${PARAM}_tau${DCLA_TAU}_a${DCLA_ALPHA}"
fi
PARAM="${PARAM}_seed${SEED}"

# Set temperature (VCD uses 1.0 per official paper, others use 0)
if [ "$DECODE" == "vcd" ]; then
    TEMPERATURE=1
else
    TEMPERATURE=0
fi

echo "=========================================="
echo "CHAIR Evaluation: ${DECODE}"
echo "=========================================="
echo "Model: ${CKPT_DIR}/${CKPT}"
echo "GPUs: ${gpu_list} (${CHUNKS} chunks)"
echo "Subset: ${SUBSET_SIZE} images"
[ "$DECODE" == "vcd" ] && echo "VCD: alpha=${VCD_ALPHA}, beta=${VCD_BETA}, noise_step=${VCD_NOISE_STEP}, gamma=${VCD_GAMMA}, temperature=${TEMPERATURE}"
[ "$DECODE" == "ffn_weaken" ] && echo "FFN-Weaken: layer=${FFN_WEAKEN_LAYER}, strength=${FFN_WEAKEN_STRENGTH}"
[ "$DECODE" == "dcla" ] && echo "DCLA: tau=${DCLA_TAU}, alpha=${DCLA_ALPHA}"
echo ""

# Set default VTI data dir
if [ "$DECODE" == "vti" ] && [ -z "$VTI_DATA_DIR" ]; then
    VTI_DATA_DIR="${DEFAULT_COCO_DIR}"
    echo "[VTI] Using default COCO directory: ${VTI_DATA_DIR}"
fi

# Build decode-specific arguments
DECODE_ARGS=""
if [ "$DECODE" == "pai" ]; then
    DECODE_ARGS="--pai-alpha ${PAI_ALPHA} --pai-gamma ${PAI_GAMMA} ${PAI_CFG}"
elif [ "$DECODE" == "vista" ]; then
    DECODE_ARGS="${VISTA_VSV} --vista-vsv-lambda ${VISTA_VSV_LAMBDA} ${VISTA_SLA} --vista-sla-layers ${VISTA_SLA_LAYERS} --vista-sla-alpha ${VISTA_SLA_ALPHA}"
elif [ "$DECODE" == "vti" ]; then
    DECODE_ARGS="${VTI_VISUAL} ${VTI_TEXTUAL} --vti-alpha-visual ${VTI_ALPHA_VISUAL} --vti-alpha-textual ${VTI_ALPHA_TEXTUAL} --vti-num-demos ${VTI_NUM_DEMOS}"
    [ -n "$VTI_DATA_DIR" ] && DECODE_ARGS="${DECODE_ARGS} --vti-data-dir ${VTI_DATA_DIR}"
elif [ "$DECODE" == "opera" ]; then
    DECODE_ARGS="--opera-scale-factor ${OPERA_SCALE_FACTOR} --opera-threshold ${OPERA_THRESHOLD} --opera-num-attn-candidates ${OPERA_NUM_ATTN_CANDIDATES} --opera-num-beams ${OPERA_NUM_BEAMS}"
elif [ "$DECODE" == "damo" ]; then
    DECODE_ARGS="--damo-alpha ${DAMO_ALPHA} --damo-beta1 ${DAMO_BETA1} --damo-beta2 ${DAMO_BETA2} --damo-tau ${DAMO_TAU} --damo-start-layer ${DAMO_START_LAYER}"
elif [ "$DECODE" == "vcd" ]; then
    DECODE_ARGS="--vcd-alpha ${VCD_ALPHA} --vcd-beta ${VCD_BETA} --vcd-noise-step ${VCD_NOISE_STEP} --vcd-gamma ${VCD_GAMMA}"
elif [ "$DECODE" == "ffn_weaken" ]; then
    DECODE_ARGS="--ffn-weaken-layer ${FFN_WEAKEN_LAYER} --ffn-weaken-strength ${FFN_WEAKEN_STRENGTH}"
elif [ "$DECODE" == "dcla" ]; then
    DECODE_ARGS="--dcla-tau ${DCLA_TAU} --dcla-alpha ${DCLA_ALPHA}"
fi

# Create output directory
ANSWERS_DIR="${OUTPUT_DIR}/${CKPT}/${PARAM}"
mkdir -p "${ANSWERS_DIR}"

echo "Step 1: Generating captions (${CHUNKS} GPUs)..."

# Run inference in parallel
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_chair \
        --model-path ${CKPT_DIR}/${CKPT} \
        --image-folder ${IMAGE_FOLDER} \
        --answers-file ${ANSWERS_DIR}/${CHUNKS}_${IDX}.jsonl \
        --question "${QUESTION}" \
        --decode ${DECODE} \
        --subset-size ${SUBSET_SIZE} \
        --seed ${SEED} \
        --num-chunks ${CHUNKS} \
        --chunk-idx ${IDX} \
        --max_new_tokens ${MAX_NEW_TOKENS} \
        --temperature ${TEMPERATURE} \
        --num_beams ${NUM_BEAMS} \
        --visual_token_num ${TOKEN} \
        --conv-mode ${CONV_MODE} \
        ${DECODE_ARGS} &
done

wait
echo "Caption generation complete!"

# Merge results
echo ""
echo "Step 2: Merging results..."
MERGED_FILE="${ANSWERS_DIR}/merge.jsonl"
> "${MERGED_FILE}"

for IDX in $(seq 0 $((CHUNKS-1))); do
    cat ${ANSWERS_DIR}/${CHUNKS}_${IDX}.jsonl >> "${MERGED_FILE}"
done

echo "Merged ${CHUNKS} chunks -> ${MERGED_FILE}"

# Evaluate CHAIR metrics
echo ""
echo "Step 3: Evaluating CHAIR metrics..."
RESULTS_FILE="${ANSWERS_DIR}/results.json"

python -m llava.eval.chair_eval \
    --cap_file "${MERGED_FILE}" \
    --image_id_key "image_id" \
    --caption_key "caption" \
    --coco_path "${COCO_ANNOTATION}" \
    --cache "${CHAIR_CACHE}" \
    --save_path "${RESULTS_FILE}"

echo ""
echo "=========================================="
echo "CHAIR Evaluation Complete!"
echo "Captions: ${MERGED_FILE}"
echo "Results: ${RESULTS_FILE}"
echo "=========================================="
