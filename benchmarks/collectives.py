"""Measure All-Reduce and All-to-All times across p devices and fit the alpha-beta model.

Run under torchrun, one process per device (journal 01 §2g):

    torchrun --nproc_per_node=8 -m benchmarks.collectives --out results/mi300x8-collectives-p8.json

For each message size m (bytes per rank) it times `all_reduce` and `all_to_all_single` on a bf16
tensor, takes the slowest rank of every iteration, and keeps the median over iterations. It then
fits T(m) = a + b*m by least squares over all sizes and maps the fit to these equations:

* All-Reduce, ring (Eq. allreduce):  T = 2(p-1) alpha + 2 (p-1)/p m beta
* All-to-All, pairwise (Eq. alltoall): T = (p-1) alpha + (p-1)/p m beta

The library chooses its own algorithm per size (ring, tree, one-shot), so alpha and beta are
effective values under that mapping, not properties of the link. The raw table is kept so a
prediction can use the measured time at a given m instead of the fit.

`--backend gloo` runs on CPU (for tests); the default `nccl` is RCCL on ROCm.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def _sizes(lo: int, hi: int, extra: list[int]) -> list[int]:
    out, s = [], lo
    while s <= hi:
        out.append(s)
        s *= 2
    return sorted(set(out + extra))


def _time_op(op: str, nbytes: int, p: int, dev: torch.device, iters: int, warmup: int) -> float:
    n = max(p, nbytes // 2)
    n -= n % p                      # all_to_all_single splits the tensor evenly over ranks
    x = torch.ones(n, dtype=torch.bfloat16, device=dev)
    y = torch.empty_like(x)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    times = []
    for i in range(warmup + iters):
        dist.barrier()
        sync()
        t0 = time.perf_counter()
        if op == "all_reduce":
            dist.all_reduce(x)
        else:
            dist.all_to_all_single(y, x)
        sync()
        # on `dev`: an nccl/RCCL group has no CPU backend
        dt = torch.tensor([time.perf_counter() - t0], dtype=torch.float64, device=dev)
        dist.all_reduce(dt, op=dist.ReduceOp.MAX)   # the slowest rank sets the step time
        if i >= warmup:
            times.append(dt.item())
    return statistics.median(times)


def _fit(rows: list[tuple[int, float]]) -> tuple[float, float]:
    """Least squares T = a + b m."""
    n = len(rows)
    mx = sum(m for m, _ in rows) / n
    my = sum(t for _, t in rows) / n
    sxx = sum((m - mx) ** 2 for m, _ in rows)
    b = sum((m - mx) * (t - my) for m, t in rows) / sxx
    return my - b * mx, b


def fit_alpha_beta(op: str, p: int, rows: list[tuple[int, float]]) -> dict:
    a, b = _fit(rows)
    if op == "all_reduce":
        alpha, beta = a / (2 * (p - 1)), b / (2 * (p - 1) / p)
    else:
        alpha, beta = a / (p - 1), b / ((p - 1) / p)
    return {"intercept_s": a, "slope_s_per_byte": b, "alpha_s": alpha, "beta_s_per_byte": beta,
            "link_bandwidth_bytes_per_s": (1 / beta) if beta > 0 else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="nccl")
    ap.add_argument("--min-bytes", type=int, default=1024)
    ap.add_argument("--max-bytes", type=int, default=256 * 2**20)
    ap.add_argument("--extra-bytes", default="",
                    help="comma list of exact sizes, e.g. the decode messages B*h*b_a")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args(argv)

    dist.init_process_group(args.backend)
    rank, p = dist.get_rank(), dist.get_world_size()
    if args.backend == "nccl":
        dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
        torch.cuda.set_device(dev)
    else:
        dev = torch.device("cpu")
    extra = [int(x) for x in args.extra_bytes.split(",") if x]
    sizes = _sizes(args.min_bytes, args.max_bytes, extra)

    res = {"schema": "perflab.collectives/1", "world_size": p, "backend": args.backend,
           "torch": torch.__version__, "runtime": torch.version.hip or torch.version.cuda,
           "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "iters": args.iters, "ops": {}}
    for op in ("all_reduce", "all_to_all"):
        rows = []
        for m in sizes:
            iters = args.iters if m <= 16 * 2**20 else max(5, args.iters // 3)
            rows.append((m, _time_op(op, m, p, dev, iters, args.warmup)))
        res["ops"][op] = {"table": [{"bytes": m, "median_s": t} for m, t in rows],
                          "fit": fit_alpha_beta(op, p, rows) if p > 1 else None,
                          # large sizes dominate a plain least squares; alpha from <= 64 KiB only
                          "fit_small": fit_alpha_beta(op, p, [r for r in rows if r[0] <= 65536])
                          if p > 1 and sum(r[0] <= 65536 for r in rows) >= 2 else None}
        if rank == 0:
            f = res["ops"][op]["fit"]
            if f:
                print(f"p={p} {op}: alpha={f['alpha_s']*1e6:.2f} us  "
                      f"beta^-1={f['link_bandwidth_bytes_per_s']/1e9 if f['link_bandwidth_bytes_per_s'] else 0:.1f} GB/s")
    if rank == 0:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
