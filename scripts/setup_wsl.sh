#!/usr/bin/env bash
# One-time setup of the benchmark environment inside WSL2 Ubuntu 24.04 (single NVIDIA GPU).
# Run as your Linux user from the repository root:   bash scripts/setup_wsl.sh
#
# The NVIDIA driver lives on the Windows side; WSL2 exposes it as /usr/lib/wsl/lib/libcuda.so.
# Never install a Linux NVIDIA driver inside WSL. vLLM's wheels bring their own CUDA runtime.
set -euo pipefail

VLLM_VERSION="${VLLM_VERSION:-}"        # pin it, e.g. VLLM_VERSION=0.x.y; recorded in results
VENV="${VENV:-$HOME/perflab-venv}"     # on the Linux filesystem: /mnt/d is far slower

echo "== GPU visible from WSL?"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "== system packages"
sudo apt-get update -qq
sudo apt-get install -y -qq build-essential cmake git curl python3-venv python3-dev \
    libcurl4-openssl-dev numactl hwloc pciutils

echo "== python venv at $VENV"
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
if [ -n "$VLLM_VERSION" ]; then
  "$VENV/bin/pip" install "vllm==$VLLM_VERSION"
else
  "$VENV/bin/pip" install vllm
fi
"$VENV/bin/pip" install -q -r requirements.txt datasets

echo "== native load generator"
cmake -S benchmarks/loadgen -B benchmarks/loadgen/build -DCMAKE_BUILD_TYPE=Release
cmake --build benchmarks/loadgen/build -j

echo "== versions"
"$VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda, '| gpu', torch.cuda.get_device_name(0))"
echo "done. activate with: source $VENV/bin/activate"
