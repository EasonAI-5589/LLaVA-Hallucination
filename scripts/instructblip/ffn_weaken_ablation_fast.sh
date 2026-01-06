#!/bin/bash
# InstructBLIP FFN Weaken POPE Ablation Study - FAST VERSION
# Uses batch processing to load model once per experiment
#
# Speed improvement: 3x faster (model loads once per config, not per split)

set -e

source /share/project/guoyichen/miniconda3/etc/profile.d/conda.sh
conda activate llava

cd /share/project/guoyichen/llava-Hallucination

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LOG_FILE="ffn_weaken_instructblip_ablation_fast.log"

echo "=====================================" | tee -a $LOG_FILE
echo "InstructBLIP FFN Weaken POPE Ablation (FAST)" | tee -a $LOG_FILE
echo "Start time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE

# GPU setup
gpu_list="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}
echo "Using ${CHUNKS} GPUs: ${gpu_list}" | tee -a $LOG_FILE

DATA_DIR="${DATA_DIR:-/share/project/guoyichen/eval}"
PROJECT_DIR=$(dirname $(dirname $(dirname $(realpath $0))))

# Function to run one experiment with batch processing
run_experiment() {
    local DECODE=$1
    local DATASET=$2
    local EXTRA_ARGS=$3

    local POPE_DIR="${DATA_DIR}/pope/${DATASET}"
    local OUTPUT_DIR="${PROJECT_DIR}/results/instructblip/vicuna7b/pope/${DATASET}/${DECODE}"

    # Set image folder
    case $DATASET in
        coco|aokvqa) IMAGE_FOLDER="${DATA_DIR}/pope/val2014" ;;
        gqa) IMAGE_FOLDER="${DATA_DIR}/gqa/data/images" ;;
    esac

    # Build comma-separated file lists for all 3 splits
    local Q_FILES="${POPE_DIR}/${DATASET}_pope_random.json,${POPE_DIR}/${DATASET}_pope_popular.json,${POPE_DIR}/${DATASET}_pope_adversarial.json"

    mkdir -p "${OUTPUT_DIR}/chunks_random" "${OUTPUT_DIR}/chunks_popular" "${OUTPUT_DIR}/chunks_adversarial"

    echo "Running: $DECODE on $DATASET (batch mode)" | tee -a $LOG_FILE

    # Run parallel inference on all GPUs - each GPU processes all 3 splits
    for IDX in $(seq 0 $((CHUNKS-1))); do
        local A_FILES="${OUTPUT_DIR}/chunks_random/${CHUNKS}_${IDX}.jsonl,${OUTPUT_DIR}/chunks_popular/${CHUNKS}_${IDX}.jsonl,${OUTPUT_DIR}/chunks_adversarial/${CHUNKS}_${IDX}.jsonl"

        CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m instructblip.evaluate.model_vqa_pope \
            --model-type vicuna7b \
            --question-files "$Q_FILES" \
            --answers-files "$A_FILES" \
            --image-folder "$IMAGE_FOLDER" \
            --num-chunks ${CHUNKS} \
            --chunk-idx ${IDX} \
            --num-beams 1 \
            --max-new-tokens 10 \
            --temperature 1.0 \
            --decode $DECODE \
            $EXTRA_ARGS &
    done
    wait

    # Merge results for each split
    for SPLIT in random popular adversarial; do
        local ANSWER_FILE="${OUTPUT_DIR}/answers_${SPLIT}.jsonl"
        > "$ANSWER_FILE"
        for IDX in $(seq 0 $((CHUNKS-1))); do
            cat "${OUTPUT_DIR}/chunks_${SPLIT}/${CHUNKS}_${IDX}.jsonl" >> "$ANSWER_FILE"
        done
    done

    # Run evaluation
    local QUESTION_FILE_WITH_CATEGORY="${DATA_DIR}/pope/${DATASET}_test.jsonl"
    local MERGED_ANSWER_FILE="${OUTPUT_DIR}/answers_merged.jsonl"
    > "$MERGED_ANSWER_FILE"
    for SPLIT in random popular adversarial; do
        cat "${OUTPUT_DIR}/answers_${SPLIT}.jsonl" >> "$MERGED_ANSWER_FILE"
    done

    python llava/eval/eval_pope.py \
        --annotation-dir "$POPE_DIR" \
        --question-file "$QUESTION_FILE_WITH_CATEGORY" \
        --result-file "$MERGED_ANSWER_FILE" 2>&1 | tee -a $LOG_FILE
}

# ==========================================
# Step 0: Greedy Baseline
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 0] Running Greedy Baseline..." | tee -a $LOG_FILE

for DATASET in coco gqa aokvqa; do
    run_experiment "greedy" "$DATASET" ""
done

echo "Baseline complete!" | tee -a $LOG_FILE

# ==========================================
# Step 1: Strength Ablation (Layer=18 fixed)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 1] Strength Ablation (Layer=18 fixed)" | tee -a $LOG_FILE

STRENGTHS=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)

for STRENGTH in "${STRENGTHS[@]}"; do
    echo "Testing Strength=$STRENGTH, Layer=18" | tee -a $LOG_FILE
    for DATASET in coco gqa aokvqa; do
        run_experiment "ffn_weaken" "$DATASET" "--ffn-weaken-layer 18 --ffn-weaken-strength $STRENGTH"
    done
done

# ==========================================
# Step 2: Layer Ablation (Strength=0.5 fixed)
# ==========================================
echo "" | tee -a $LOG_FILE
echo "[Step 2] Layer Ablation (Strength=0.5 fixed)" | tee -a $LOG_FILE

LAYERS=(14 15 16 17 18 19 20 21 22)

for LAYER in "${LAYERS[@]}"; do
    echo "Testing Layer=$LAYER, Strength=0.5" | tee -a $LOG_FILE
    for DATASET in coco gqa aokvqa; do
        run_experiment "ffn_weaken" "$DATASET" "--ffn-weaken-layer $LAYER --ffn-weaken-strength 0.5"
    done
done

echo "" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
echo "Ablation Complete!" | tee -a $LOG_FILE
echo "End time: $(date)" | tee -a $LOG_FILE
echo "=====================================" | tee -a $LOG_FILE
