# llm-tail-latency-lab

Reproducible benchmarking of LLM inference on vLLM, from a 12 GB consumer GPU to four AMD
Instinct MI300X: tail latency, tensor parallelism, quantization and energy per token.

By **Osvaldo Janeri Filho** (UTFPR, Brazil) · [ORCID 0009-0000-5869-4947](https://orcid.org/0009-0000-5869-4947)

> 📄 **Research paper: to be published soon.** This repository holds the benchmark harness, the
> sweep configurations and selected results. The manuscript, the full analysis and the complete
> data will be linked here on publication.

## What is here

- **A benchmark harness** that drives vLLM through sweeps of parallelism, KV cache, batching and
  quantization, and reports tail latency with confidence intervals. It withholds any speedup
  whose output quality it cannot verify.
- **Infrastructure as code** for the same serving stack: Docker, Kubernetes, SLURM, Terraform.
- **Selected results** from tests on an RTX 3060, an H100 and four MI300X.

## Selected results

| Test | Hardware, model | Result |
|---|---|---|
| Prefix caching, shared 512-token prefix, 3.0 req/s (above the capacity without caching) | RTX 3060, Qwen2.5-3B | requests within the latency objectives (TTFT 2 s, TPOT 100 ms): 0-1.6 % without caching, 98-99 % with it |
| Chunked prefill, 1024- against 4096-token budget, two highest loads | RTX 3060, Qwen2.5-3B | p99 inter-token latency 52-64 % lower without prefix caching, 24-39 % lower with it |
| Quantization, decode-heavy, concurrency 1 | RTX 3060, Qwen2.5-3B | FP8 weights: 1.6x output tokens/s and perplexity +0.47 %, but it fails the quality check on 500 prompts (greedy agreement with BF16 0.40, floor 0.5). INT4-AWQ: 2.4x decode rate, but it also fails |
| Tensor parallelism, concurrency 1 | 4x MI300X, Qwen2.5-72B | time per output token 1.84x lower on two GPUs and 3.15x lower on four |
| Batching and energy, concurrency 1 against 128 | H100 and MI300X, Qwen2.5-7B | about 54x less GPU energy per output token |

**Conclusions so far**
- On a workload with a shared prefix, prefix caching had the largest effect of the settings tested.
- A small prefill budget protects inter-token latency under high load. At low load with caching on, it made it 7-23 % worse.
- A quantization speedup means nothing without a quality check: INT4-AWQ and FP8 both failed it. FP8 had passed a first check on only 8 prompts. The check measures difference from BF16, not accuracy on a task.
- On the MI300X, tensor parallelism reduced the time per token up to four GPUs and used more energy per token.

**Limits.** Synthetic workloads, few models, two or three repetitions per cell. The MI300X
runs used a rented virtual machine and the H100 a cloud container. Each result holds for its
hardware, model and load, and should not be read as a general ranking of GPUs.

Summaries of two RTX 3060 sweeps are in `results/`. The FP8 quality and speedup columns there rest on the first check, on 8 prompts,
and are superseded by the 500-prompt check above (corrected 2026-12-27). The other results in the table come from
data that will be released with the paper.

## Architecture

```mermaid
flowchart LR
  subgraph cfg[configs/sweeps/*.yaml]
    S[server axes<br/>TP · quant · KV · batching]
    W[workloads<br/>prefill- / decode-heavy]
    L[load<br/>concurrency or Poisson]
  end
  subgraph harness[benchmarks/]
    R[run_sweep.py]
    C[client.py<br/>Python asyncio]
    N[loadgen/<br/>C++ libcurl]
    G[gpu_monitor.py<br/>VRAM · clocks · throttling]
    A[accuracy.py<br/>perplexity · greedy agreement]
    M[metadata.py<br/>HW · driver · commit]
  end
  subgraph infra[infra/]
    D[docker]
    K[k8s]
    SL[slurm]
    T[terraform]
  end
  E[(vLLM / llama.cpp<br/>OpenAI-compatible server)]
  cfg --> R
  R -->|launch / health| E
  R --> C & N -->|stream /v1/completions| E
  R --> G & A & M
  A --> E
  infra -.deploys.-> E
  R --> J[(results/&lt;sweep&gt;/<br/>cell.json + requests.jsonl)]
  J --> SU[summarize.py] --> P[plot_results.py]
```

Per server configuration (one server launch): health check → accuracy sanity check →
for each workload × load level × repetition: warm-up (discarded) → measured run with GPU
telemetry → `cell.json` + raw per-request timings.

## Repository layout

```
infra/
  docker/      Dockerfile (pinned vLLM base, CUDA or ROCm), docker-compose.yml (+ llama.cpp profile)
  k8s/         deployment.yaml: GPU requests, startup/readiness probes, Prometheus annotations
  slurm/       bench_job.sbatch: exclusive node, NUMA/GPU/NIC topology capture, pinning
  terraform/   one GPU VM on AWS, SSH-only from one CIDR, cloud-init runtime setup
benchmarks/
  run_sweep.py     sweep driver (server lifecycle, cells, resume)
  workload.py      exact-length synthetic requests, shared prefixes, Poisson arrivals
  client.py        streaming load generator (closed and open loop)
  loadgen/         native C++ load generator (same cells, no Python in the timed path)
  metrics.py       percentiles + order-statistic CIs, TTFT/TPOT/ITL, SLO attainment
  gpu_monitor.py   peak VRAM, clocks, temperature, throttle events
  accuracy.py      perplexity + greedy agreement vs. a reference precision; decode check for KV quantization
  metadata.py      hardware/driver/package/commit provenance
  summarize.py     result files -> summary.csv / summary.md (quality-gated speedups)
  plot_results.py  latency–throughput, TTFT vs load, quantization trade-off
configs/sweeps/    one YAML per sweep
results/           calibration and summaries of two RTX 3060 sweeps
tests/             unit tests + end-to-end test against tests/fake_server.py
```

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -t .          # no GPU needed

# perplexity data for the accuracy check
pip install datasets && python scripts/fetch_eval_data.py
```

**Single GPU, local vLLM** (the sweep starts and stops `vllm serve` itself):

```bash
pip install vllm                                   # pin the version; it is recorded
python -m benchmarks.run_sweep --config configs/sweeps/01-baseline-prefill-vs-decode.yaml --dry-run
python -m benchmarks.run_sweep --config configs/sweeps/01-baseline-prefill-vs-decode.yaml
python -m benchmarks.summarize results/01-baseline-prefill-vs-decode
python -m benchmarks.plot_results results/01-baseline-prefill-vs-decode
```

**Windows + one consumer GPU (WSL2)** — the setup used for the RTX 3060 runs:

```powershell
wsl --install -d Ubuntu-24.04
```
```bash
# inside Ubuntu, from the repository (e.g. /mnt/d/llm-tail-latency-lab)
VENV=$HOME/perflab-venv bash scripts/setup_wsl.sh
source $HOME/perflab-venv/bin/activate
python scripts/fetch_eval_data.py
python -m benchmarks.run_sweep --config configs/sweeps/rtx3060/01-baseline-prefill-vs-decode.yaml
```
The NVIDIA driver stays on Windows; do not install one inside WSL. Close GPU-heavy Windows
applications while measuring: the same GPU drives the display. Single-socket desktops have
one NUMA node, so pin server and client to disjoint cores instead
(`--server-prefix "taskset -c 0-7"` and run the client under `taskset -c 8-11`).

**Docker:**

```bash
MODEL=Qwen/Qwen2.5-7B-Instruct docker compose -f infra/docker/docker-compose.yml up -d vllm
python -m benchmarks.run_sweep --config <sweep with one server config> --external http://localhost:8000
```

**SLURM (bare metal):**

```bash
sbatch -p <partition> --export=ALL,SWEEP=configs/sweeps/03-quantization-vs-accuracy-tradeoff.yaml \
  infra/slurm/bench_job.sbatch
```

**Cloud VM:** `cd infra/terraform && terraform apply -var allowed_ssh_cidr=<your-ip>/32 -var key_name=<key>`,
then SSH in (the output prints an SSH tunnel command) and follow the single-GPU steps.
`terraform destroy` when finished — GPU instances bill by the hour.

**Kubernetes:** `kubectl apply -f infra/k8s/deployment.yaml`, port-forward the service, and
use `--external`. Kubernetes runs are kept apart from bare-metal results (see below).

## Methodology

Rules the harness is built around. Not every run meets all of them: the runs above have two or three
repetitions, and the cloud runs are not bare metal.

| Concern | Rule | Where it is enforced |
|---|---|---|
| Metrics | TTFT, TPOT, ITL and E2E per request; p50/p95/p99 **with 95 % CIs** (order statistics); means never headlined | `metrics.py` |
| Sample size | a p99 CI needs ≥ 563 requests per cell | `metrics.min_samples`, configs |
| Load | closed loop (concurrency) to map capacity; **open-loop Poisson** for tail latency, so queueing is not hidden | `client.py`, `workload.py` |
| Exact work | prompts as token IDs (exact input length); `ignore_eos` + `min_tokens` (exact output length) | `workload.py`, `client.py` |
| Warm-up | discarded warm-up at the same load before each measured run | `run_sweep.measure` |
| Client overhead | Python and C++ generators run on the same cells; the difference is reported | `loadgen/` |
| Thermal/power | VRAM, clocks, temperature, throttle reasons sampled every 0.5 s; throttled runs flagged | `gpu_monitor.py` |
| Placement | exclusive node, server and client on different NUMA nodes, topology captured | `slurm/bench_job.sbatch` |
| Provenance | GPU/driver/CUDA-or-ROCm, packages, engine version, image, git commit (+ dirty flag) in every result | `metadata.py` |
| Quality | perplexity and greedy agreement vs. a reference precision; **no speedup printed for a cell that is unverified or fails the tolerance** | `accuracy.py`, `summarize.py` |
| Repetitions | ≥ 3 independent server launches per configuration; between-run spread shown as whiskers | configs, `plot_results.py` |
| Environments | bare-metal (SLURM) results and Kubernetes results are never pooled | README |

Hypotheses and pass/fail criteria are written down before each run, except in runs marked exploratory.

Comments in the code and configurations that cite `journal` sections or decision numbers such as
`d-0018` refer to internal notes that are not published yet.

## Security notes

- No credentials in the repository. `HF_TOKEN` comes from the environment or a Kubernetes
  Secret created out of band.
- Result files record a hash of the hostname, not the hostname; no IPs are recorded.
- The Terraform module opens SSH to one CIDR and refuses `0.0.0.0/0`; the inference API is
  reached through an SSH tunnel, never exposed.

## License

MIT — see `LICENSE`.
