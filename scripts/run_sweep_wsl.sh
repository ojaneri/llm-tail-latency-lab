#!/bin/bash
# Run one sweep inside WSL with the perf-lab venv active. Keep the calling wsl.exe session
# open for the whole run: WSL shuts the VM down when no session is attached, which kills a
# nohup'd sweep mid-cell. Resumes: cells already written are skipped (no --force).
#   wsl.exe -d Ubuntu-24.04 -u root -- bash scripts/run_sweep_wsl.sh configs/sweeps/rtx3060/01-....yaml results/sweep01.log
set -u
cfg=$1
log=$2
cd "$(dirname "$0")/.."
source "${PERFLAB_VENV:-/root/perflab-venv}/bin/activate"
# HF cache: default /root/.cache/huggingface (where sweeps 01-03 downloaded the checkpoints)
python -u -m benchmarks.run_sweep --config "$cfg" --out results > "$log" 2>&1
echo "EXIT=$?" >> "$log"
