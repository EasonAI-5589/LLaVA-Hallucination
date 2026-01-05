#!/bin/bash
# MME evaluation with decoding strategies
# Usage: bash mme_decode.sh --decode greedy
#        bash mme_decode.sh --decode pai
#        bash mme_decode.sh --decode vista --vsv --sla

# Default arguments
DECODE="greedy"
TOKEN=576

# PAI parameters (Official ECCV 2024 Section 5.1)
ALPHA=0.5
GAMMA=1.1
USE_CFG="--pai-use-cfg"

# VISTA parameters (Official ICML 2025)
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
DEFAULT_COCO_DIR="/share/project/guoyichen/eval/pope"

# DAMO parameters (Official ICLR 2025 - Table 6 LLaVA CHAIR/MME)
DAMO_ALPHA=0.7
DAMO_BETA1=0.05       # Lower for MME/CHAIR
DAMO_BETA2=0.20
DAMO_TAU=-0.30
DAMO_START_LAYER=1

# VCD parameters (Official CVPR 2024 - Section 4.1, use 500 for CHAIR/MME)
VCD_ALPHA=1.0
VCD_BETA=0.1
VCD_NOISE_STEP=500     # 500 for CHAIR/MME, 999 for POPE
VCD_GAMMA=0.1

# ILD parameters (Iterative Latent Denoising - MME uses same as POPE: ILD-1)
ILD_CRITICAL_LAYERS="17 18 19 20"
ILD_DENOISE_STEPS=1    # ILD-1 for discriminative tasks
ILD_BASE_STRENGTH=0.7
ILD_MOMENTUM=0.9
ILD_NOISE_THRESHOLD=0.5

# VCLS parameters (Visual-Contrastive Latent Steering - Lightweight + Efficient)
VCLS_STRENGTH=0.02      # MME optimal (from ILD ablation)
VCLS_LAYERS="18"        # Layer 18 is the key layer
VCLS_NULL_TYPE="zero"   # Null image type
VCLS_TASK_TYPE="mme"    # Task type for strength selection
VCLS_CONDITIONAL="--vcls-conditional"  # Only steer when needed

# FFN Weaken parameters (Residual Analysis Based - Layer 18 Critical)
FFN_WEAKEN_LAYER=18     # Layer 18 is the key decision layer
FFN_WEAKEN_STRENGTH=0.02  # MME uses lower strength than POPE

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --decode)     DECODE="$2"; shift 2 ;;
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
        # DAMO options
        --damo-alpha)       DAMO_ALPHA="$2"; shift 2 ;;
        --damo-beta1)       DAMO_BETA1="$2"; shift 2 ;;
        --damo-beta2)       DAMO_BETA2="$2"; shift 2 ;;
        --damo-tau)         DAMO_TAU="$2"; shift 2 ;;
        --damo-start-layer) DAMO_START_LAYER="$2"; shift 2 ;;
        # VCD options
        --vcd-alpha)      VCD_ALPHA="$2"; shift 2 ;;
        --vcd-beta)       VCD_BETA="$2"; shift 2 ;;
        --vcd-noise-step) VCD_NOISE_STEP="$2"; shift 2 ;;
        --vcd-gamma)      VCD_GAMMA="$2"; shift 2 ;;
        # ILD options
        --ild-critical-layers) ILD_CRITICAL_LAYERS="$2"; shift 2 ;;
        --ild-denoise-steps)   ILD_DENOISE_STEPS="$2"; shift 2 ;;
        --ild-base-strength)   ILD_BASE_STRENGTH="$2"; shift 2 ;;
        --ild-momentum)        ILD_MOMENTUM="$2"; shift 2 ;;
        --ild-noise-threshold) ILD_NOISE_THRESHOLD="$2"; shift 2 ;;
        # VCLS options
        --vcls-strength)    VCLS_STRENGTH="$2"; shift 2 ;;
        --vcls-layers)      VCLS_LAYERS="$2"; shift 2 ;;
        --vcls-null-type)   VCLS_NULL_TYPE="$2"; shift 2 ;;
        --vcls-task-type)   VCLS_TASK_TYPE="$2"; shift 2 ;;
        --vcls-conditional) VCLS_CONDITIONAL="--vcls-conditional"; shift ;;
        --no-vcls-conditional) VCLS_CONDITIONAL="--no-vcls-conditional"; shift ;;
        # FFN Weaken options
        --ffn-weaken-layer)    FFN_WEAKEN_LAYER="$2"; shift 2 ;;
        --ffn-weaken-strength) FFN_WEAKEN_STRENGTH="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 --decode <greedy|pai|vista|vti|damo|vcd|ild|vcls>"
            echo ""
            echo "PAI options (Official ECCV 2024):"
            echo "  --alpha       Attention amplification (default: 0.5)"
            echo "  --gamma       CFG guidance scale (default: 1.1)"
            echo ""
            echo "VISTA options (Official ICML 2025):"
            echo "  --vsv         Enable Visual Steering Vector"
            echo "  --vsv-lambda  VSV strength (default: 0.01)"
            echo "  --sla         Enable Self-Logits Augmentation"
            echo "  --sla-alpha   SLA mix weight (default: 0.3)"
            echo ""
            echo "DAMO options (Official ICLR 2025 - Table 6 LLaVA CHAIR/MME):"
            echo "  --damo-alpha  Soft weight exponential decay (default: 0.7)"
            echo "  --damo-beta1  Current hidden weight (default: 0.05)"
            echo "  --damo-beta2  Aggregated hidden weight (default: 0.20)"
            echo "  --damo-tau    Cosine similarity threshold (default: -0.30)"
            echo ""
            echo "VCD options (Official CVPR 2024):"
            echo "  --vcd-alpha      Contrastive weight (default: 1.0)"
            echo "  --vcd-beta       Plausibility threshold (default: 0.1)"
            echo "  --vcd-noise-step Diffusion steps (default: 500 for MME)"
            echo ""
            echo "VCLS options (Visual-Contrastive Latent Steering - Lightweight):"
            echo "  --vcls-strength    Steering strength (default: 0.02 for MME)"
            echo "  --vcls-layers      Critical layers (default: 18)"
            echo "  --vcls-null-type   Null image type: zero/gaussian/diffusion (default: zero)"
            echo "  --vcls-task-type   Task type: auto/pope/mme/chair (default: mme)"
            echo ""
            echo "FFN Weaken options (Residual Analysis Based):"
            echo "  --ffn-weaken-layer    Target layer (default: 18)"
            echo "  --ffn-weaken-strength Weakening strength (default: 0.02 for MME)"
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
CKPT="llava-v1.5-7b"
SPLIT="llava_mme"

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
    # Convert layers "17 18 19 20" to "17-20" for filename
    ILD_LAYERS_SHORT=$(echo "$ILD_CRITICAL_LAYERS" | awk '{print $1"-"$NF}')
    PARAM="${PARAM}_L${ILD_LAYERS_SHORT}_s${ILD_DENOISE_STEPS}_str${ILD_BASE_STRENGTH}_th${ILD_NOISE_THRESHOLD}_m${ILD_MOMENTUM}"
elif [ "$DECODE" == "vcls" ]; then
    PARAM="${PARAM}_L${VCLS_LAYERS}_str${VCLS_STRENGTH}_${VCLS_NULL_TYPE}"
elif [ "$DECODE" == "ffn_weaken" ]; then
    PARAM="${PARAM}_L${FFN_WEAKEN_LAYER}_str${FFN_WEAKEN_STRENGTH}"
fi

# Set temperature (VCD uses 1.0, others use 0)
if [ "$DECODE" == "vcd" ]; then
    TEMPERATURE=1
else
    TEMPERATURE=0
fi

echo "==> MME Decode: $DECODE, Token: $TOKEN"
[ "$DECODE" == "pai" ] && echo "    PAI: alpha=${ALPHA}, CFG=${USE_CFG:-off}, gamma=${GAMMA}"
[ "$DECODE" == "vista" ] && echo "    VISTA: VSV=${USE_VSV:-off}(lambda=${VSV_LAMBDA}), SLA=${USE_SLA:-off}(alpha=${SLA_ALPHA})"
[ "$DECODE" == "vti" ] && echo "    VTI: visual=${USE_VTI_VISUAL}(alpha=${ALPHA_VISUAL}), textual=${USE_VTI_TEXTUAL}(alpha=${ALPHA_TEXTUAL})"
[ "$DECODE" == "damo" ] && echo "    DAMO: alpha=${DAMO_ALPHA}, beta1=${DAMO_BETA1}, beta2=${DAMO_BETA2}, tau=${DAMO_TAU}"
[ "$DECODE" == "vcd" ] && echo "    VCD: alpha=${VCD_ALPHA}, beta=${VCD_BETA}, noise_step=${VCD_NOISE_STEP}, temperature=${TEMPERATURE}"
[ "$DECODE" == "ild" ] && echo "    ILD: steps=${ILD_DENOISE_STEPS}, strength=${ILD_BASE_STRENGTH}, layers=${ILD_CRITICAL_LAYERS}"
[ "$DECODE" == "vcls" ] && echo "    VCLS: strength=${VCLS_STRENGTH}, layers=${VCLS_LAYERS}, null_type=${VCLS_NULL_TYPE}"
[ "$DECODE" == "ffn_weaken" ] && echo "    FFN-Weaken: layer=${FFN_WEAKEN_LAYER}, strength=${FFN_WEAKEN_STRENGTH}"

# Set default VTI data dir
if [ "$DECODE" == "vti" ] && [ -z "$VTI_DATA_DIR" ]; then
    VTI_DATA_DIR="${DEFAULT_COCO_DIR}"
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

# Python path
PYTHON="/share/project/guoyichen/miniconda3/envs/llava/bin/python"

# Run inference
echo "==> Running inference on ${CHUNKS} GPUs..."
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} $PYTHON -m llava.eval.model_vqa_loader \
        --model-path ${CKPT_DIR}/${CKPT} \
        --question-file ./playground/data/eval/MME/${SPLIT}.jsonl \
        --image-folder ${DATA_DIR}/MME/MME_Benchmark_release_version \
        --answers-file ./playground/data/eval/MME/answers/${SPLIT}/${CKPT}/${PARAM}/${CHUNKS}_${IDX}.jsonl \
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
echo "==> Merging results..."
output_file=./playground/data/eval/MME/answers/${SPLIT}/${CKPT}/${PARAM}/merge.jsonl

> "$output_file"

for IDX in $(seq 0 $((CHUNKS-1))); do
    cat ./playground/data/eval/MME/answers/${SPLIT}/${CKPT}/${PARAM}/${CHUNKS}_${IDX}.jsonl >> "$output_file"
done

# Convert format and evaluate
echo "==> Converting answer format..."
cd ./playground/data/eval/MME

$PYTHON convert_answer_to_mme.py \
    --experiment ${SPLIT}/${CKPT}/${PARAM}/merge

echo "==> Calculating MME scores..."
cd eval_tool

$PYTHON calculation.py --results_dir answers/${SPLIT}/${CKPT}/${PARAM}

echo "==> Done! Results saved to: playground/data/eval/MME/answers/${SPLIT}/${CKPT}/${PARAM}/"
