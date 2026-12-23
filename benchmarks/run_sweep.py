"""Sweep runner.

    python -m benchmarks.run_sweep --config configs/sweeps/01-baseline-prefill-vs-decode.yaml
    python -m benchmarks.run_sweep --config ... --dry-run          # list cells, run nothing
    python -m benchmarks.run_sweep --config ... --external http://localhost:8000

Structure of a sweep: the cartesian product of ``server`` axes defines server
configurations (each one is a server launch: TP, quantization, KV/batching knobs); inside
each, the product of workloads x load levels x repetitions defines measured cells.

Output, per cell: ``<out>/<sweep>/<cell>.json`` (config + metadata + summary) and
``<cell>.requests.jsonl`` (raw per-request timings, so every statistic can be recomputed).
Existing cells are skipped, so an interrupted sweep resumes; ``--force`` re-runs them.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from . import accuracy, metadata, metrics
from .client import build_payload, run_load
from .gpu_monitor import GpuMonitor
from .server import Server
from .server_metrics import ServerMetricsMonitor
from .workload import arrival_offsets, load_corpus_tokens, make_requests

NATIVE_LOADGEN = Path(__file__).parent / "loadgen" / "build" / "loadgen"


def server_configs(sweep: dict) -> list[dict]:
    axes = sweep["server"]
    keys = list(axes)
    combos = itertools.product(*(v if isinstance(v, list) else [v] for v in axes.values()))
    out = []
    for values in combos:
        cfg = dict(zip(keys, values))
        variant = sweep.get("quant_variants", {}).get(cfg.get("quant", ""), {})
        cfg["model"] = variant.get("model", sweep["model"])
        # A variant that swaps the checkpoint must pin its own revision; the sweep-level
        # revision belongs to the sweep-level model only.
        cfg["revision"] = variant.get("revision") if "model" in variant else sweep.get("revision")
        cfg.update({k: v for k, v in variant.items() if k not in ("model", "revision")})
        out.append(cfg)
    return out


def server_id(cfg: dict) -> str:
    parts = [f"tp{cfg.get('tp', 1)}", str(cfg.get("quant", "default"))]
    for key, tag in (("gpu_memory_utilization", "gmu"), ("max_num_batched_tokens", "mbt"),
                     ("max_num_seqs", "mns"), ("kv_cache_dtype", "kv")):
        if cfg.get(key) is not None:
            parts.append(f"{tag}{cfg[key]}")
    for key, tag in (("enable_chunked_prefill", "cp"), ("enable_prefix_caching", "pc")):
        if cfg.get(key) is not None:
            parts.append(f"{tag}{int(bool(cfg[key]))}")
    return "-".join(parts)


def run_native(base_url: str, model: str, engine: str, requests, mode: str, value: float,
               seed: int) -> list[dict]:
    """Delegate the timed part to the C++ load generator (see benchmarks/loadgen)."""
    if not NATIVE_LOADGEN.exists():
        sys.exit(f"native load generator not built: {NATIVE_LOADGEN} (see benchmarks/loadgen/README.md)")
    offsets = arrival_offsets(len(requests), value, seed) if mode == "poisson" else [0.0] * len(requests)
    with tempfile.TemporaryDirectory() as tmp:
        inp, outp = Path(tmp) / "in.tsv", Path(tmp) / "out.tsv"
        with open(inp, "w", encoding="utf-8") as f:
            for r, off in zip(requests, offsets):
                body = json.dumps(build_payload(r, model, engine), separators=(",", ":"))
                f.write(f"{r.idx}\t{int(off * 1e9)}\t{body}\n")
        concurrency = int(value) if mode == "concurrency" else 0
        subprocess.run([str(NATIVE_LOADGEN), base_url.rstrip("/") + "/v1/completions",
                        str(inp), str(outp), str(concurrency)], check=True)
        by_idx = {r.idx: r for r in requests}
        recs = []
        for line in outp.read_text(encoding="utf-8").splitlines():
            idx, t_send, status, chunks = line.split("\t")
            req = by_idx[int(idx)]
            ts = [int(x) for x in chunks.split(",") if x]
            rec = {"idx": req.idx, "input_len": req.input_len,
                   "requested_output_len": req.output_len, "t_send": int(t_send),
                   "error": None if status == "200" and ts else f"http {status}",
                   "t_first": ts[0] if ts else None, "t_last": ts[-1] if ts else None,
                   "itl_ms": [(b - a) / 1e6 for a, b in zip(ts, ts[1:])], "n_chunks": len(ts),
                   # ignore_eos + min_tokens make the output length exact on vLLM
                   "output_len": req.output_len if ts else None}
            recs.append(rec)
        return sorted(recs, key=lambda d: d["idx"])


_CORPUS_CACHE: dict = {}


def per_level(spec, value) -> int:
    """A count that is either one number or a ``{load value: count}`` map."""
    return int(spec[value] if isinstance(spec, dict) else spec)


def corpus_for(workload: dict, sweep: dict) -> list[int] | None:
    """Tokenized corpus for a text workload (once per process), None for random tokens."""
    src = workload.get("prompt_source")
    if not src:
        return None
    key = (src["file"], src.get("skip_chars", 0), sweep["model"], sweep.get("revision"))
    if key not in _CORPUS_CACHE:
        _CORPUS_CACHE[key] = load_corpus_tokens(src, sweep["model"], sweep.get("revision"))
    return _CORPUS_CACHE[key]


def measure(args, sweep, base_url, model, engine, workload, mode, value,
            rep) -> tuple[list, dict, dict | None]:
    seed = int(sweep.get("seed", 0)) * 1000 + rep
    if sweep.get("seed_per_cell"):
        # Fresh prompts at every load level: without this, every level replays the first
        # level's prompts on the same server launch and the prefix cache serves them.
        seed += 100 * (1 + list(sweep["load"]["values"]).index(value))
    corpus = corpus_for(workload, sweep)
    warm = make_requests(workload, per_level(sweep.get("warmup_requests", 0), value), seed + 7919, corpus)
    reqs = make_requests(workload, per_level(sweep["requests_per_point"], value), seed, corpus)
    keep_text = bool(sweep.get("save_output_text", False))
    if keep_text and args.loadgen == "native":
        sys.exit("save_output_text needs the python load generator")
    loader = run_native if args.loadgen == "native" else (
        lambda *a: asyncio.run(run_load(*a, keep_text=keep_text)))
    if warm:   # warm-up: same load shape, results discarded
        loader(base_url, model, engine, warm, mode, value, seed + 1)
    # Engine-side counters (queue depth, KV usage, preemptions, prefix hits) scraped from
    # /metrics over the same window. ``server_metrics_interval_s: 0`` in the sweep disables it.
    interval = float(sweep.get("server_metrics_interval_s", 1.0))
    smon = ServerMetricsMonitor(base_url, interval) if interval > 0 else None
    with GpuMonitor() as mon, (smon or contextlib.nullcontext()):
        records = loader(base_url, model, engine, reqs, mode, value, seed)
    gpu = mon.summary()
    if sweep.get("save_gpu_samples"):
        gpu["_samples"] = list(mon.samples)
    return records, gpu, smon.summary() if smon else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--external", help="use an already running server at this base URL")
    ap.add_argument("--server-prefix", default="", help="command prefix, e.g. a numactl binding")
    ap.add_argument("--topology-dir", type=Path, help="topology snapshot dir (SLURM job)")
    ap.add_argument("--loadgen", choices=["python", "native"], default="python")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    sweep = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    engine = sweep.get("engine", "vllm")
    configs = server_configs(sweep)
    if args.external and len(configs) > 1:
        sys.exit("--external can serve exactly one server configuration; "
                 f"this sweep has {len(configs)}. Narrow the `server` axes.")
    load = sweep["load"]
    cells = [(cfg, w, v, rep) for cfg in configs for w in sweep["workloads"]
             for v in load["values"] for rep in range(int(sweep.get("repetitions", 1)))]
    print(f"{sweep['name']}: {len(configs)} server config(s), {len(cells)} cell(s)")
    if args.dry_run:
        for cfg, w, v, rep in cells:
            print(f"  {server_id(cfg)}  {w['name']}  {load['mode']}={v}  rep={rep}")
        return 0

    out_dir = args.out / sweep["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    host_meta = metadata.collect({"topology_dir": str(args.topology_dir) if args.topology_dir else None})

    for cfg in configs:
        sid = server_id(cfg)
        todo = [c for c in cells if c[0] is cfg and (args.force or not (
            out_dir / f"{sid}-{c[1]['name']}-{load['mode']}{c[2]}-r{c[3]}.json").exists())]
        if not todo:
            print(f"[{sid}] all cells present, skipping")
            continue
        print(f"[{sid}] starting server")
        with Server(engine, cfg["model"], cfg, out_dir / f"{sid}.server.log", port=args.port,
                    prefix=args.server_prefix, external=args.external) as srv:
            served_model = cfg["model"]
            acc_path = out_dir / f"{sid}.accuracy.json"
            if sweep.get("accuracy") and (args.force or not acc_path.exists()):
                print(f"[{sid}] accuracy sanity check")
                acc_path.write_text(json.dumps(accuracy.run_checks(
                    engine, srv.base_url, served_model,
                    {**sweep["accuracy"], "max_prefill": cfg.get("max_num_batched_tokens")}), indent=2))
            for _, workload, value, rep in todo:
                cell = f"{sid}-{workload['name']}-{load['mode']}{value}-r{rep}"
                print(f"  {cell}")
                records, gpu, engine_metrics = measure(args, sweep, srv.base_url, served_model, engine,
                                       workload, load["mode"], value, rep)
                samples = gpu.pop("_samples", None)
                if samples is not None:
                    (out_dir / f"{cell}.gpu.jsonl").write_text(
                        "".join(json.dumps(s) + "\n" for s in samples))
                raw = out_dir / f"{cell}.requests.jsonl"
                raw.write_text("".join(json.dumps(r) + "\n" for r in records))
                result = {
                    "schema": "perflab.cell/1",
                    "sweep": sweep["name"], "cell": cell, "server_id": sid,
                    "engine": engine, "server_config": cfg, "server_command": srv.command,
                    "server_version": srv.version_info(),
                    "workload": workload, "load": {"mode": load["mode"], "value": value},
                    "repetition": rep, "loadgen": args.loadgen,
                    "summary": metrics.summarize(
                        records, sweep.get("slo"),
                        skip_first=int(value) if load["mode"] == "concurrency" else 0),
                    "gpu_telemetry": gpu,
                    "server_metrics": engine_metrics,
                    "accuracy_file": acc_path.name if acc_path.exists() else None,
                    "raw_requests_file": raw.name,
                    "metadata": host_meta,
                }
                (out_dir / f"{cell}.json").write_text(json.dumps(result, indent=2))
                if gpu.get("throttled"):
                    print(f"  WARNING {cell}: throttle event during measurement -- see gpu_telemetry")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
