#!/bin/bash

# Usage: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/v1_5/7b/eval.sh mustdrop 128

METHOD=${1}
TOKEN=${2}

if [ -z "$METHOD" ] || [ -z "$TOKEN" ]; then
    echo "Usage: bash scripts/v1_5/7b/eval.sh <METHOD> <TOKEN>"
    echo "Example: bash scripts/v1_5/7b/eval.sh mustdrop 128"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Eval tasks (excluding chair and ablation scripts)
TASKS=(
    "mme"
    "pope"
    "vqav2"
    "gqa"
    "textvqa"
    "vizwiz"
    "sqa"
    "mmbench"
    "mmbench_cn"
    "mmvet"
    "llavabench"
    "seed"
)

echo "======================================"
echo "Starting evaluation loop"
echo "METHOD: ${METHOD}"
echo "TOKEN: ${TOKEN}"
echo "TASKS: ${TASKS[*]}"
echo "======================================"

for TASK in "${TASKS[@]}"; do
    echo ""
    echo "======================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: ${TASK}"
    echo "======================================"

    bash "${SCRIPT_DIR}/${TASK}.sh" ${METHOD} ${TOKEN}

    if [ $? -eq 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✓ ${TASK} completed successfully"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✗ ${TASK} failed with exit code $?"
    fi
done

echo ""
echo "======================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All tasks finished"
echo "======================================"
