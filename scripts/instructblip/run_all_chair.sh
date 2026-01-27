#!/bin/bash

# Run all 5 CHAIR methods in parallel on different GPUs

cd /share/project/guoyichen/llava-Hallucination

# Activate conda
source /opt/conda/etc/profile.d/conda.sh
conda activate llava

echo "Starting all 5 CHAIR evaluations in parallel..."
echo "Greedy -> GPU 0"
echo "PAI -> GPU 1"
echo "VCD -> GPU 2"
echo "DAMO -> GPU 3"
echo "VISTA -> GPU 4"

# Run in parallel
CUDA_VISIBLE_DEVICES=0 bash scripts/instructblip/chair.sh --decode greedy > logs/chair_greedy.log 2>&1 &
PID_GREEDY=$!

CUDA_VISIBLE_DEVICES=1 bash scripts/instructblip/chair.sh --decode pai > logs/chair_pai.log 2>&1 &
PID_PAI=$!

CUDA_VISIBLE_DEVICES=2 bash scripts/instructblip/chair.sh --decode vcd > logs/chair_vcd.log 2>&1 &
PID_VCD=$!

CUDA_VISIBLE_DEVICES=3 bash scripts/instructblip/chair.sh --decode damo > logs/chair_damo.log 2>&1 &
PID_DAMO=$!

CUDA_VISIBLE_DEVICES=4 bash scripts/instructblip/chair.sh --decode vista > logs/chair_vista.log 2>&1 &
PID_VISTA=$!

echo ""
echo "All jobs started. PIDs:"
echo "  Greedy: $PID_GREEDY"
echo "  PAI: $PID_PAI"
echo "  VCD: $PID_VCD"
echo "  DAMO: $PID_DAMO"
echo "  VISTA: $PID_VISTA"
echo ""
echo "Monitor with: tail -f logs/chair_*.log"
echo "Check GPU: nvidia-smi"

# Wait for all to complete
wait $PID_GREEDY $PID_PAI $PID_VCD $PID_DAMO $PID_VISTA

echo ""
echo "All CHAIR evaluations completed!"
