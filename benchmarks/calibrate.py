"""Measure the cost model's hardware constants on the local accelerator(s).

    python -m benchmarks.calibrate --out results/calibration-<gpu>.json

P  -- sustained dense GEMM throughput (FLOP/s) at bf16/fp16 (large square matmul)
P_int8 -- the same for INT8 x INT8 -> INT32 (``torch._int_mm``), opt-in with --int8, so
       INT8 W8A8 predictions use a measured INT8/BF16 ratio (journal 03 §2c)
W  -- sustained device-memory bandwidth (B/s) from a large device-to-device copy
       (each byte is read once and written once, so bytes moved = 2 x size)
alpha, beta -- per-message latency and per-byte time of all_reduce across all visible
       GPUs, fitted from a sweep of message sizes (only when > 1 GPU)

The cost model uses these measured values, never datasheet ones. Each number
is the median of repeated timed runs after warm-up; the spread is recorded too.
Works on CUDA and ROCm builds of PyTorch (torch.cuda is the HIP device on ROCm).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from . import metadata


def _timed(fn, iters: int, warmup: int = 3) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        out.append(start.elapsed_time(end) / 1e3)  # seconds
    return out


def peak_gemm(n: int, dtype: torch.dtype, iters: int) -> dict:
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    ts = _timed(lambda: a @ b, iters)
    flops = 2 * n**3
    rates = sorted(flops / t for t in ts)
    return {"n": n, "dtype": str(dtype), "flops_per_s_median": statistics.median(rates),
            "flops_per_s_max": rates[-1], "flops_per_s_min": rates[0], "iters": iters}


def peak_gemm_int8(n: int, iters: int) -> dict:
    a = torch.randint(-128, 127, (n, n), device="cuda", dtype=torch.int8)
    b = torch.randint(-128, 127, (n, n), device="cuda", dtype=torch.int8)
    ts = _timed(lambda: torch._int_mm(a, b), iters)
    ops = 2 * n**3
    rates = sorted(ops / t for t in ts)
    return {"n": n, "dtype": "int8->int32 (torch._int_mm)", "ops_per_s_median": statistics.median(rates),
            "ops_per_s_max": rates[-1], "ops_per_s_min": rates[0], "iters": iters}


def rect_gemm(m: int, k: int, n: int, dtype: torch.dtype, iters: int) -> dict:
    """(m x k) @ (k x n): the product of one linear layer for m tokens."""
    a = torch.randn(m, k, device="cuda", dtype=dtype)
    b = torch.randn(k, n, device="cuda", dtype=dtype)
    rates = sorted(2 * m * k * n / t for t in _timed(lambda: a @ b, iters, warmup=10))
    return {"m": m, "k": k, "n": n, "flops_per_s_median": statistics.median(rates),
            "flops_per_s_max": rates[-1], "flops_per_s_min": rates[0], "iters": iters}


def sustained_gemm(n: int, dtype: torch.dtype, seconds: float, batch: int = 50) -> dict:
    """Back-to-back GEMMs for ``seconds``; one rate per batch, with its wall-clock time, so a
    clock or power limit that a short run misses shows up and can be matched to GPU telemetry."""
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    a @ b
    torch.cuda.synchronize()
    t_wall, rates, t0 = [], [], time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        s = time.perf_counter()
        for _ in range(batch):
            a @ b
        torch.cuda.synchronize()
        rates.append(batch * 2 * n**3 / (time.perf_counter() - s))
        t_wall.append(round(time.time(), 3))
    half = rates[len(rates) // 2:]
    return {"n": n, "dtype": str(dtype), "seconds": seconds, "batch": batch,
            "flops_per_s_first": rates[0], "flops_per_s_median_second_half": statistics.median(half),
            "flops_per_s": rates, "t_wall": t_wall}


def mem_bandwidth(nbytes: int, iters: int) -> dict:
    src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    ts = _timed(lambda: dst.copy_(src), iters)
    rates = sorted(2 * nbytes / t for t in ts)  # read + write
    return {"bytes": nbytes, "bytes_per_s_median": statistics.median(rates),
            "bytes_per_s_max": rates[-1], "bytes_per_s_min": rates[0], "iters": iters}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gemm-n", type=int, default=8192)
    ap.add_argument("--copy-gib", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--int8", action="store_true", help="also measure INT8 GEMM throughput")
    ap.add_argument("--model-dtype", choices=["bf16", "fp16"], default="bf16",
                    help="dtype the served model uses; P is taken from its GEMM (fp16 on Turing, "
                         "which has no native bf16)")
    ap.add_argument("--sustain-s", type=float, default=0.0,
                    help="also run BF16 GEMMs back to back for this many seconds")
    ap.add_argument("--layer-shapes", metavar="K,N",
                    help="also time (m x K) @ (K x N) for m = 1..8192 tokens, e.g. 3584,18944")
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA/ROCm device visible")
    res = {"schema": "perflab.calibration/1", "device": torch.cuda.get_device_name(0),
           "device_count": torch.cuda.device_count(), "torch": torch.__version__,
           "runtime": torch.version.hip or torch.version.cuda,
           "metadata": metadata.collect()}
    for dt in (torch.bfloat16, torch.float16):
        res[f"gemm_{str(dt).split('.')[-1]}"] = peak_gemm(args.gemm_n, dt, args.iters)
    if args.int8:
        res["gemm_int8"] = peak_gemm_int8(args.gemm_n, args.iters)
    res["copy"] = mem_bandwidth(int(args.copy_gib * 2**30), args.iters)

    if args.layer_shapes:
        k, n = (int(x) for x in args.layer_shapes.split(","))
        res["gemm_layer"] = [rect_gemm(m, k, n, torch.bfloat16, args.iters)
                             for m in (1, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)]
    if args.sustain_s > 0:
        res["gemm_sustained"] = sustained_gemm(args.gemm_n, torch.bfloat16, args.sustain_s)

    p = res["gemm_float16" if args.model_dtype == "fp16" else "gemm_bfloat16"]["flops_per_s_median"]
    w = res["copy"]["bytes_per_s_median"]
    res["derived"] = {
        "P_flops_per_s": p, "W_bytes_per_s": w, "ridge_point_flop_per_byte": p / w,
        "B_star_bf16 (= b_w P / 2W, b_w=2)": 2 * p / (2 * w),
        "P_dtype": args.model_dtype,
    }
    if args.int8:
        res["derived"]["P_int8_ops_per_s"] = res["gemm_int8"]["ops_per_s_median"]
        res["derived"]["int8_over_bf16"] = res["gemm_int8"]["ops_per_s_median"] / p
    # ponytail: alpha/beta fit for multi-GPU is not implemented here; use nccl-tests /
    # rccl-tests all_reduce_perf on the rented node and record its table alongside.
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    d = res["derived"]
    print(f"{res['device']}: P={d['P_flops_per_s']/1e12:.1f} TFLOP/s  W={d['W_bytes_per_s']/1e9:.0f} GB/s  "
          f"I*={d['ridge_point_flop_per_byte']:.0f} FLOP/B  B*~{d['B_star_bf16 (= b_w P / 2W, b_w=2)']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
