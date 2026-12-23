# Benchmark image: vLLM OpenAI-compatible server + this repository's harness.
#
# Reproducibility: never benchmark against a floating tag. Build with an explicit,
# pinned base image (ideally a digest), e.g.
#   docker build --build-arg BASE_IMAGE=vllm/vllm-openai@sha256:<digest> -f infra/docker/Dockerfile .
# The harness records the server's reported version and BASE_IMAGE in every result file.
#
# ROCm (AMD Instinct): pass a ROCm vLLM base image instead, e.g. one from the rocm/vllm
# repository, pinned the same way. Nothing else in this file is CUDA-specific.
ARG BASE_IMAGE=vllm/vllm-openai:latest
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
ENV PERFLAB_BASE_IMAGE=${BASE_IMAGE} \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/hf

# Topology/telemetry tools used by benchmarks/perflab/metadata.py.
RUN apt-get update \
 && apt-get install -y --no-install-recommends numactl hwloc pciutils util-linux git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/perflab
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY benchmarks/ benchmarks/
COPY configs/ configs/

# The vLLM base image's entrypoint starts the API server; the harness image is the same
# image run with a different command (see docker-compose.yml, service `bench`).
