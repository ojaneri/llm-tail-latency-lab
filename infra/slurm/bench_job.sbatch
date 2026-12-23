#!/usr/bin/env bash
# Bare-metal benchmark job. This is the path that produces bare-metal numbers.
#
#   sbatch --export=ALL,SWEEP=configs/sweeps/01-baseline-prefill-vs-decode.yaml infra/slurm/bench_job.sbatch
#
# Partition/account names are site-specific: pass them on the command line (-p, -A),
# never commit them here.
#SBATCH --job-name=perflab
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive                 # no co-tenants: they are a source of tail latency
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm-%j.out

set -euo pipefail

: "${SWEEP:?set SWEEP=<path to sweep yaml>}"
: "${PERFLAB_VENV:=.venv}"          # venv or container with vLLM + requirements.txt
RUN_DIR="results/run-${SLURM_JOB_ID}"
mkdir -p "${RUN_DIR}/topology"

# ---- 1. Environment pinning -------------------------------------------------------
export CUDA_DEVICE_ORDER=PCI_BUS_ID      # stable GPU numbering = stable topology
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export NCCL_DEBUG=WARN
# Record (not set) site NCCL/RCCL tuning so runs are comparable:
env | grep -E '^(NCCL|RCCL|UCX|HSA|HIP|CUDA|ROCR)_' | sort > "${RUN_DIR}/topology/env.txt" || true

# ---- 2. Topology and platform snapshot --------------------------------------------
{
  echo "job=${SLURM_JOB_ID} node=$(hostname -s) date=$(date -u +%FT%TZ)"
  uname -a
} > "${RUN_DIR}/topology/host.txt"
lscpu                       > "${RUN_DIR}/topology/lscpu.txt"
numactl --hardware          > "${RUN_DIR}/topology/numa.txt"        2>&1 || true
lstopo-no-graphics --of txt > "${RUN_DIR}/topology/lstopo.txt"      2>&1 || true
if command -v nvidia-smi >/dev/null; then
  nvidia-smi topo -m        > "${RUN_DIR}/topology/gpu_topo.txt"
  nvidia-smi -q             > "${RUN_DIR}/topology/gpu_query.txt"
  nvidia-smi --query-gpu=index,clocks.max.sm,clocks.max.mem,power.limit --format=csv \
                            > "${RUN_DIR}/topology/gpu_clocks.csv"
elif command -v rocm-smi >/dev/null; then
  rocm-smi --showtopo       > "${RUN_DIR}/topology/gpu_topo.txt"
  rocm-smi --showallinfo    > "${RUN_DIR}/topology/gpu_query.txt"
fi
command -v ibv_devinfo >/dev/null && ibv_devinfo > "${RUN_DIR}/topology/rdma.txt" 2>&1 || true

# ---- 3. Placement ------------------------------------------------------------------
# Server on NUMA node 0 (closest to GPUs 0..N-1 on most 2-socket boards -- CHECK
# numa.txt / gpu_topo.txt for this machine); load generator on the other socket so the
# client never competes with the server for cores or memory bandwidth.
SERVER_NUMA="${SERVER_NUMA:-0}"
CLIENT_NUMA="${CLIENT_NUMA:-1}"

source "${PERFLAB_VENV}/bin/activate"

# The sweep launches and stops the server itself for every server configuration
# (TP, quantization, KV settings); the command prefix pins it.
srun --cpu-bind=none \
  numactl --cpunodebind="${CLIENT_NUMA}" --membind="${CLIENT_NUMA}" \
  python -m benchmarks.run_sweep \
    --config "${SWEEP}" \
    --out "${RUN_DIR}" \
    --server-prefix "numactl --cpunodebind=${SERVER_NUMA} --membind=${SERVER_NUMA}" \
    --topology-dir "${RUN_DIR}/topology"
