#!/bin/bash
# POPE evaluation with decoding strategies
# Usage: bash pope_decode.sh --decode pai --dataset coco  # uses official alpha=0.5, gamma=1.1, cfg
#        bash pope_decode.sh --decode vista --dataset coco --vsv [--vsv-lambda 0.1] [--sla]
#        bash pope_decode.sh --decode vti --dataset coco [--alpha-visual 0.9] [--alpha-textual 0.9]

# Default arguments
DECODE="greedy"
DATASET="coco"
TOKEN=576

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
DEFAULT_COCO_DIR="/share/project/guoyichen/eval/pope"  # Default COCO directory for VTI

# DAMO parameters (Official ICLR 2025 hyperparameters - Table 6 LLaVA POPE)
DAMO_ALPHA=0.7        # Soft weight exponential decay
DAMO_BETA1=0.20       # Weight for current hidden states
DAMO_BETA2=0.40       # Weight for aggregated hidden states
DAMO_TAU=-0.30        # Cosine similarity threshold (can be negative!)
DAMO_START_LAYER=1

# VCD parameters (Official CVPR 2024 Highlight - Section 4.1)
VCD_ALPHA=1.0         # Contrastive decoding weight α
VCD_BETA=0.1          # Adaptive plausibility threshold β
VCD_NOISE_STEP=999    # Diffusion noise steps (999 for POPE, 500 for CHAIR)
VCD_GAMMA=0.1         # Noise level per step γ

# ILD parameters (Iterative Latent Denoising - from latent_denoising_plan.md)
ILD_CRITICAL_LAYERS="17 18 19 20"  # Layers for denoising (0-indexed)
ILD_DENOISE_STEPS=1                # 1=ILD-1 (one-shot), 3=ILD-3 (iterative)
ILD_BASE_STRENGTH=0.7              # Base denoising strength [0, 1]
ILD_MOMENTUM=0.9                   # EMA momentum for trend estimation
ILD_NOISE_THRESHOLD=0.5            # Noise detection threshold

# VCLS parameters (Visual-Contrastive Latent Steering - Lightweight + Efficient)
VCLS_STRENGTH=0.1       # POPE optimal (strong for binary)
VCLS_LAYERS="18"        # Layer 18 is the key layer
VCLS_NULL_TYPE="zero"   # Null image type
VCLS_TASK_TYPE="pope"   # Task type for strength selection
VCLS_CONDITIONAL="--vcls-conditional"  # Only steer when needed

# FFN Weaken parameters (Based on residual analysis - Layer 18 FFN weakening)
FFN_WEAKEN_LAYER=18     # Target layer for FFN weakening
FFN_WEAKEN_STRENGTH=0.5 # Weakening strength (0.5 = reduce by 50%)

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
        # DAMO options (Official ICLR 2025 hyperparameters - Table 6)
        --damo-alpha)           DAMO_ALPHA="$2"; shift 2 ;;
        --damo-beta1)           DAMO_BETA1="$2"; shift 2 ;;
        --damo-beta2)           DAMO_BETA2="$2"; shift 2 ;;
        --damo-tau)             DAMO_TAU="$2"; shift 2 ;;
        --damo-start-layer)     DAMO_START_LAYER="$2"; shift 2 ;;
        # VCD options (Official CVPR 2024 Highlight - Section 4.1)
        --vcd-alpha)            VCD_ALPHA="$2"; shift 2 ;;
        --vcd-beta)             VCD_BETA="$2"; shift 2 ;;
        --vcd-noise-step)       VCD_NOISE_STEP="$2"; shift 2 ;;
        --vcd-gamma)            VCD_GAMMA="$2"; shift 2 ;;
        # ILD options (Iterative Latent Denoising)
        --ild-critical-layers)  ILD_CRITICAL_LAYERS="$2"; shift 2 ;;
        --ild-denoise-steps)    ILD_DENOISE_STEPS="$2"; shift 2 ;;
        --ild-base-strength)    ILD_BASE_STRENGTH="$2"; shift 2 ;;
        --ild-momentum)         ILD_MOMENTUM="$2"; shift 2 ;;
        --ild-noise-threshold)  ILD_NOISE_THRESHOLD="$2"; shift 2 ;;
        # VCLS options
        --vcls-strength)    VCLS_STRENGTH="$2"; shift 2 ;;
        --vcls-layers)      VCLS_LAYERS="$2"; shift 2 ;;
        --vcls-null-type)   VCLS_NULL_TYPE="$2"; shift 2 ;;
        --vcls-task-type)   VCLS_TASK_TYPE="$2"; shift 2 ;;
        --vcls-conditional) VCLS_CONDITIONAL="--vcls-conditional"; shift ;;
        --no-vcls-conditional) VCLS_CONDITIONAL="--no-vcls-conditional"; shift ;;
        # FFN Weaken options (Based on residual analysis)
        --ffn-weaken-layer)     FFN_WEAKEN_LAYER="$2"; shift 2 ;;
        --ffn-weaken-strength)  FFN_WEAKEN_STRENGTH="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 --decode <greedy|pai|vista|vti|damo|vcd|ild|vcls> --dataset <gqa|coco|aokvqa>"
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
            echo "DAMO options (Official ICLR 2025 - Table 6 LLaVA POPE):"
            echo "  --damo-alpha            Soft weight exponential decay (default: 0.7)"
            echo "  --damo-beta1            Weight for current hidden (default: 0.20)"
            echo "  --damo-beta2            Weight for aggregated hidden (default: 0.40)"
            echo "  --damo-tau              Cosine similarity threshold (default: -0.30)"
            echo "  --damo-start-layer      Start layer for correction (default: 1)"
            echo ""
            echo "VCD options (Official CVPR 2024 Highlight - Section 4.1):"
            echo "  --vcd-alpha             Contrastive decoding weight α (default: 1.0)"
            echo "  --vcd-beta              Adaptive plausibility threshold β (default: 0.1)"
            echo "  --vcd-noise-step        Diffusion noise steps (default: 999 for POPE)"
            echo "  --vcd-gamma             Noise level per step γ (default: 0.1)"
            echo ""
            echo "ILD options (Iterative Latent Denoising):"
            echo "  --ild-critical-layers   Layer indices for denoising (default: 17 18 19 20)"
            echo "  --ild-denoise-steps     Number of iterations: 1 (ILD-1) or 3 (ILD-3) (default: 1)"
            echo "  --ild-base-strength     Base denoising strength [0,1] (default: 0.7)"
            echo "  --ild-momentum          EMA momentum for trend (default: 0.9)"
            echo "  --ild-noise-threshold   Noise detection threshold (default: 0.5)"
            echo ""
            echo "VCLS options (Visual-Contrastive Latent Steering - Lightweight):"
            echo "  --vcls-strength    Steering strength (default: 0.1 for POPE)"
            echo "  --vcls-layers      Critical layers (default: 18)"
            echo "  --vcls-null-type   Null image type: zero/gaussian/diffusion (default: zero)"
            echo "  --vcls-task-type   Task type: auto/pope/mme/chair (default: pope)"
            echo ""
            echo "FFN Weaken options (Based on residual analysis - Layer 18 FFN):"
            echo "  --ffn-weaken-layer     Target layer for FFN weakening (default: 18)"
            echo "  --ffn-weaken-strength  Weakening strength, 0.5 = reduce by 50% (default: 0.5)"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# GPU setup (default: 8 GPUs)
gpu_list="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

# Paths
CKPT_DIR="/share/project/guoyichen/models"
DATA_DIR="/share/project/guoyichen/eval"
IMAGE_BASE="/share/project/guoyichen/eval/pope"
CKPT="llava-v1.5-7b"

# Dataset configuration
if [ "$DATASET" == "gqa" ]; then
    SPLIT="gqa_test"
    IMAGE_FOLDER=/share/project/guoyichen/eval/gqa/data/images
    ANNO_DIR=${DATA_DIR}/pope/gqa
elif [ "$DATASET" == "aokvqa" ]; then
    SPLIT="aokvqa_test"
    IMAGE_FOLDER=${IMAGE_BASE}/val2014
    ANNO_DIR=${DATA_DIR}/pope/aokvqa
elif [ "$DATASET" == "coco" ]; then
    SPLIT="coco_test"
    IMAGE_FOLDER=${IMAGE_BASE}/val2014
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
    PARAM="${PARAM}_a${DAMO_ALPHA}_b1${DAMO_BETA1}_b2${DAMO_BETA2}_t${DAMO_TAU}"
elif [ "$DECODE" == "vcd" ]; then
    PARAM="${PARAM}_a${VCD_ALPHA}_b${VCD_BETA}_n${VCD_NOISE_STEP}"
elif [ "$DECODE" == "ild" ]; then
    PARAM="${PARAM}_s${ILD_DENOISE_STEPS}_str${ILD_BASE_STRENGTH}"
elif [ "$DECODE" == "vcls" ]; then
    PARAM="${PARAM}_L${VCLS_LAYERS}_str${VCLS_STRENGTH}_${VCLS_NULL_TYPE}"
elif [ "$DECODE" == "ffn_weaken" ]; then
    PARAM="${PARAM}_L${FFN_WEAKEN_LAYER}_str${FFN_WEAKEN_STRENGTH}"
fi

# Set temperature (VCD uses 1.0 per official paper, others use 0)
if [ "$DECODE" == "vcd" ]; then
    TEMPERATURE=1
else
    TEMPERATURE=0
fi

echo "==> Dataset: $DATASET, Decode: $DECODE, Token: $TOKEN"
[ "$DECODE" == "pai" ] && echo "    PAI: alpha=${ALPHA}, CFG=${USE_CFG:-off}, gamma=${GAMMA}"
[ "$DECODE" == "vista" ] && echo "    VISTA: VSV=${USE_VSV:-off}(lambda=${VSV_LAMBDA}), SLA=${USE_SLA:-off}(alpha=${SLA_ALPHA})"
[ "$DECODE" == "vti" ] && echo "    VTI: visual=${USE_VTI_VISUAL}(alpha=${ALPHA_VISUAL}), textual=${USE_VTI_TEXTUAL}(alpha=${ALPHA_TEXTUAL})"
[ "$DECODE" == "damo" ] && echo "    DAMO: alpha=${DAMO_ALPHA}, beta1=${DAMO_BETA1}, beta2=${DAMO_BETA2}, tau=${DAMO_TAU}"
[ "$DECODE" == "vcd" ] && echo "    VCD: alpha=${VCD_ALPHA}, beta=${VCD_BETA}, noise_step=${VCD_NOISE_STEP}, gamma=${VCD_GAMMA}, temperature=${TEMPERATURE}"
[ "$DECODE" == "ild" ] && echo "    ILD: denoise_steps=${ILD_DENOISE_STEPS}, base_strength=${ILD_BASE_STRENGTH}, critical_layers=[${ILD_CRITICAL_LAYERS}]"
[ "$DECODE" == "vcls" ] && echo "    VCLS: strength=${VCLS_STRENGTH}, layers=${VCLS_LAYERS}, null_type=${VCLS_NULL_TYPE}"
[ "$DECODE" == "ffn_weaken" ] && echo "    FFN Weaken: layer=${FFN_WEAKEN_LAYER}, strength=${FFN_WEAKEN_STRENGTH}"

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
    DECODE_ARGS="--damo-alpha ${DAMO_ALPHA} --damo-beta1 ${DAMO_BETA1} --damo-beta2 ${DAMO_BETA2} --damo-tau ${DAMO_TAU} --damo-start-layer ${DAMO_START_LAYER}"
elif [ "$DECODE" == "vcd" ]; then
    DECODE_ARGS="--vcd-alpha ${VCD_ALPHA} --vcd-beta ${VCD_BETA} --vcd-noise-step ${VCD_NOISE_STEP} --vcd-gamma ${VCD_GAMMA}"
elif [ "$DECODE" == "ild" ]; then
    DECODE_ARGS="--ild-critical-layers ${ILD_CRITICAL_LAYERS} --ild-denoise-steps ${ILD_DENOISE_STEPS} --ild-base-strength ${ILD_BASE_STRENGTH} --ild-momentum ${ILD_MOMENTUM} --ild-noise-threshold ${ILD_NOISE_THRESHOLD}"
elif [ "$DECODE" == "vcls" ]; then
    DECODE_ARGS="--vcls-strength ${VCLS_STRENGTH} --vcls-layers ${VCLS_LAYERS} --vcls-null-type ${VCLS_NULL_TYPE} --vcls-task-type ${VCLS_TASK_TYPE} ${VCLS_CONDITIONAL}"
elif [ "$DECODE" == "ffn_weaken" ]; then
    DECODE_ARGS="--ffn-weaken-layer ${FFN_WEAKEN_LAYER} --ffn-weaken-strength ${FFN_WEAKEN_STRENGTH}"
fi

# Python path (use conda env if available)
PYTHON="${LLAVA_PYTHON:-/opt/conda/envs/llava/bin/python}"

# Run inference
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} $PYTHON -m llava.eval.model_vqa_loader \
        --model-path ${CKPT_DIR}/${CKPT} \
        --question-file ${DATA_DIR}/pope/${SPLIT}.jsonl \
        --image-folder ${IMAGE_FOLDER} \
        --answers-file ./playground/data/eval/pope/answers/${SPLIT}/${CKPT}/${PARAM}/${CHUNKS}_${IDX}.jsonl \
        --num-chunks ${CHUNKS} \
        --chunk-idx ${IDX} \
        --visual_token_num ${TOKEN} \
        --temperature ${TEMPERATURE} \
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
$PYTHON llava/eval/eval_pope.py \
    --annotation-dir ${ANNO_DIR} \
    --question-file ${DATA_DIR}/pope/${SPLIT}.jsonl \
    --result-file $output_file
