"""Python load generator: streams OpenAI-compatible /v1/completions and timestamps every
chunk at the client. Two arrival modes:

* ``concurrency`` -- closed loop, N requests in flight. Comparable with most published
  serving benchmarks, but it slows arrivals when the server slows down, which hides
  queueing (coordinated omission).
* ``poisson`` -- open loop at a fixed request rate. Use it for tail latency.

Client overhead is real in Python (event loop, GIL, JSON parsing). The native generator in
``benchmarks/loadgen`` exists to measure exactly how much; see journal entry 01.
"""
from __future__ import annotations

import asyncio
import json
import time

import aiohttp

from .workload import Request, arrival_offsets


def now_ns() -> int:
    return time.perf_counter_ns()


def build_payload(req: Request, model: str, engine: str) -> dict:
    body = {
        "model": model,
        "prompt": req.prompt_tokens,
        "max_tokens": req.output_len,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
    }
    if engine == "vllm":
        body["min_tokens"] = req.output_len
        body["stream_options"] = {"include_usage": True}
    return body


async def _send(session: aiohttp.ClientSession, url: str, req: Request, payload: dict,
                keep_text: bool = False) -> dict:
    rec = {"idx": req.idx, "input_len": req.input_len, "requested_output_len": req.output_len,
           "t_send": now_ns(), "t_first": None, "t_last": None, "output_len": None,
           "itl_ms": [], "error": None}
    chunk_ns: list[int] = []
    texts: list[str] = []
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                rec["error"] = f"http {resp.status}: {(await resp.text())[:200]}"
                return rec
            async for raw in resp.content:            # iterates line by line
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                obj = json.loads(data)
                choices = obj.get("choices") or []
                if choices and choices[0].get("text"):
                    chunk_ns.append(now_ns())
                    if keep_text:
                        texts.append(choices[0]["text"])
                usage = obj.get("usage")
                if usage and usage.get("completion_tokens") is not None:
                    rec["output_len"] = usage["completion_tokens"]
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec
    if not chunk_ns:
        rec["error"] = "no tokens received"
        return rec
    rec["t_first"], rec["t_last"] = chunk_ns[0], chunk_ns[-1]
    rec["itl_ms"] = [(b - a) / 1e6 for a, b in zip(chunk_ns, chunk_ns[1:])]
    rec["n_chunks"] = len(chunk_ns)
    if keep_text:
        rec["text"] = "".join(texts)
    if rec["output_len"] is None:
        # Engines that do not report usage: one chunk per token is the common case.
        rec["output_len"] = len(chunk_ns)
    return rec


async def run_load(base_url: str, model: str, engine: str, requests: list[Request],
                   mode: str, value: float, seed: int, timeout_s: float = 600,
                   keep_text: bool = False) -> list[dict]:
    url = base_url.rstrip("/") + "/v1/completions"
    # limit=0: no client-side connection cap. A capped pool queues requests in the client
    # and that queueing would be misattributed to the server's TTFT.
    # Keep idle connections for less time than the server does (uvicorn closes idle
    # keep-alive connections after 5 s). Otherwise, at low Poisson rates the client reuses a
    # socket the server is closing and the request fails with ServerDisconnectedError
    # before reaching the engine — a harness artifact (seen in sweep 02, 1 of 600 at 0.75 req/s).
    conn = aiohttp.TCPConnector(limit=0, force_close=False, keepalive_timeout=2.0)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=timeout_s)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        payloads = [build_payload(r, model, engine) for r in requests]
        if mode == "concurrency":
            queue: asyncio.Queue = asyncio.Queue()
            for item in zip(requests, payloads):
                queue.put_nowait(item)
            results: list[dict] = []

            async def worker():
                while True:
                    try:
                        r, p = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    results.append(await _send(session, url, r, p, keep_text))

            await asyncio.gather(*(worker() for _ in range(int(value))))
            return sorted(results, key=lambda d: d["idx"])
        if mode == "poisson":
            offsets = arrival_offsets(len(requests), float(value), seed)
            t0 = time.perf_counter()
            tasks = []
            for r, p, off in zip(requests, payloads, offsets):
                delay = t0 + off - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(asyncio.create_task(_send(session, url, r, p, keep_text)))
            return list(await asyncio.gather(*tasks))
        raise ValueError(f"unknown load mode: {mode!r}")
