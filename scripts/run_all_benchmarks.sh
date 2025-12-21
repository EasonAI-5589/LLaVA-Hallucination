#!/bin/bash
# Run all hallucination benchmarks and collect results
# Usage: bash scripts/run_all_benchmarks.sh [--model llava|mplug] [--methods "greedy,pai,vista,damo"]

set -e

# Defaults
MODEL="llava"
METHODS="greedy,pai,vista,damo"
DATASETS="coco"
RESULTS_DIR="./results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)    MODEL="$2"; shift 2 ;;
        --methods)  METHODS="$2"; shift 2 ;;
        --datasets) DATASETS="$2"; shift 2 ;;
        --results)  RESULTS_DIR="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model     llava or mplug (default: llava)"
            echo "  --methods   Comma-separated: greedy,pai,vista,damo,vti (default: greedy,pai,vista,damo)"
            echo "  --datasets  Comma-separated: coco,gqa,aokvqa (default: coco)"
            echo "  --results   Results directory (default: ./results)"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Create results directory
mkdir -p "${RESULTS_DIR}"
RESULTS_FILE="${RESULTS_DIR}/${MODEL}_${TIMESTAMP}.md"
JSON_FILE="${RESULTS_DIR}/${MODEL}_${TIMESTAMP}.json"

echo "# Benchmark Results: ${MODEL}" > "$RESULTS_FILE"
echo "" >> "$RESULTS_FILE"
echo "**Timestamp**: ${TIMESTAMP}" >> "$RESULTS_FILE"
echo "**Methods**: ${METHODS}" >> "$RESULTS_FILE"
echo "**Datasets**: ${DATASETS}" >> "$RESULTS_FILE"
echo "" >> "$RESULTS_FILE"

# Initialize JSON
echo "{" > "$JSON_FILE"
echo "  \"model\": \"${MODEL}\"," >> "$JSON_FILE"
echo "  \"timestamp\": \"${TIMESTAMP}\"," >> "$JSON_FILE"
echo "  \"results\": {" >> "$JSON_FILE"

# Script paths
if [ "$MODEL" == "llava" ]; then
    POPE_SCRIPT="scripts/v1_5/7b/pope_decode.sh"
    CHAIR_SCRIPT="scripts/v1_5/7b/chair.sh"
else
    POPE_SCRIPT="scripts/mplug_owl2/pope_decode.sh"
    CHAIR_SCRIPT="scripts/mplug_owl2/chair.sh"
fi

IFS=',' read -ra METHOD_LIST <<< "$METHODS"
IFS=',' read -ra DATASET_LIST <<< "$DATASETS"

FIRST_RESULT=true

echo "=========================================="
echo "Running benchmarks for: ${MODEL}"
echo "Methods: ${METHODS}"
echo "=========================================="

# POPE Evaluation
echo "" >> "$RESULTS_FILE"
echo "## POPE Results" >> "$RESULTS_FILE"
echo "" >> "$RESULTS_FILE"
echo "| Method | Dataset | Accuracy | Precision | Recall | F1 | Yes% |" >> "$RESULTS_FILE"
echo "|--------|---------|----------|-----------|--------|-----|------|" >> "$RESULTS_FILE"

for METHOD in "${METHOD_LIST[@]}"; do
    for DATASET in "${DATASET_LIST[@]}"; do
        echo ""
        echo "[POPE] Running ${METHOD} on ${DATASET}..."

        # Build method-specific args
        EXTRA_ARGS=""
        if [ "$METHOD" == "vista" ]; then
            EXTRA_ARGS="--vsv"
        fi

        # Run and capture output
        LOG_FILE="${RESULTS_DIR}/pope_${METHOD}_${DATASET}.log"
        bash "$POPE_SCRIPT" --decode "$METHOD" --dataset "$DATASET" $EXTRA_ARGS 2>&1 | tee "$LOG_FILE"

        # Extract metrics from log (last occurrence)
        METRICS=$(grep -E "^[0-9.]*, [0-9.]*, [0-9.]*, [0-9.]*, [0-9.]*$" "$LOG_FILE" | tail -1)
        if [ -n "$METRICS" ]; then
            F1=$(echo "$METRICS" | cut -d',' -f1 | tr -d ' ')
            ACC=$(echo "$METRICS" | cut -d',' -f2 | tr -d ' ')
            PREC=$(echo "$METRICS" | cut -d',' -f3 | tr -d ' ')
            REC=$(echo "$METRICS" | cut -d',' -f4 | tr -d ' ')
            YES=$(echo "$METRICS" | cut -d',' -f5 | tr -d ' ')

            echo "| ${METHOD} | ${DATASET} | ${ACC} | ${PREC} | ${REC} | ${F1} | ${YES} |" >> "$RESULTS_FILE"

            # JSON
            [ "$FIRST_RESULT" = false ] && echo "," >> "$JSON_FILE"
            FIRST_RESULT=false
            echo "    \"pope_${METHOD}_${DATASET}\": {\"acc\": ${ACC}, \"prec\": ${PREC}, \"rec\": ${REC}, \"f1\": ${F1}, \"yes\": ${YES}}" >> "$JSON_FILE"
        else
            echo "| ${METHOD} | ${DATASET} | ERROR | - | - | - | - |" >> "$RESULTS_FILE"
        fi
    done
done

# CHAIR Evaluation
echo "" >> "$RESULTS_FILE"
echo "## CHAIR Results" >> "$RESULTS_FILE"
echo "" >> "$RESULTS_FILE"
echo "| Method | CHAIRs | CHAIRi | Recall | Precision | F1 |" >> "$RESULTS_FILE"
echo "|--------|--------|--------|--------|-----------|-----|" >> "$RESULTS_FILE"

for METHOD in "${METHOD_LIST[@]}"; do
    echo ""
    echo "[CHAIR] Running ${METHOD}..."

    EXTRA_ARGS=""
    if [ "$METHOD" == "vista" ]; then
        EXTRA_ARGS="--vsv"
    fi

    LOG_FILE="${RESULTS_DIR}/chair_${METHOD}.log"
    bash "$CHAIR_SCRIPT" --decode "$METHOD" $EXTRA_ARGS 2>&1 | tee "$LOG_FILE"

    # Extract CHAIR metrics
    CHAIRS=$(grep "CHAIRs" "$LOG_FILE" | tail -1 | awk -F': ' '{print $2}')
    CHAIRI=$(grep "CHAIRi" "$LOG_FILE" | tail -1 | awk -F': ' '{print $2}')
    REC=$(grep "Recall" "$LOG_FILE" | tail -1 | awk -F': ' '{print $2}')
    PREC=$(grep "Precision" "$LOG_FILE" | tail -1 | awk -F': ' '{print $2}')
    F1=$(grep "F1" "$LOG_FILE" | tail -1 | awk -F': ' '{print $2}')

    if [ -n "$CHAIRS" ]; then
        echo "| ${METHOD} | ${CHAIRS} | ${CHAIRI} | ${REC} | ${PREC} | ${F1} |" >> "$RESULTS_FILE"

        [ "$FIRST_RESULT" = false ] && echo "," >> "$JSON_FILE"
        FIRST_RESULT=false
        echo "    \"chair_${METHOD}\": {\"chairs\": ${CHAIRS}, \"chairi\": ${CHAIRI}, \"recall\": ${REC}, \"prec\": ${PREC}, \"f1\": ${F1}}" >> "$JSON_FILE"
    else
        echo "| ${METHOD} | ERROR | - | - | - | - |" >> "$RESULTS_FILE"
    fi
done

# Close JSON
echo "" >> "$JSON_FILE"
echo "  }" >> "$JSON_FILE"
echo "}" >> "$JSON_FILE"

echo ""
echo "=========================================="
echo "All benchmarks complete!"
echo "Results saved to:"
echo "  - ${RESULTS_FILE}"
echo "  - ${JSON_FILE}"
echo "=========================================="

cat "$RESULTS_FILE"
