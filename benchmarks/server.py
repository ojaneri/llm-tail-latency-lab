"""Launch, health-check and stop an inference server for one server configuration."""
from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path


def vllm_command(model: str, cfg: dict, port: int) -> list[str]:
    cmd = ["vllm", "serve", model, "--port", str(port), "--seed", "0",
           "--tensor-parallel-size", str(cfg.get("tp", 1))]
    flags = {
        "gpu_memory_utilization": "--gpu-memory-utilization",
        "max_num_batched_tokens": "--max-num-batched-tokens",
        "max_num_seqs": "--max-num-seqs",
        "max_model_len": "--max-model-len",
        "dtype": "--dtype",
        "quantization": "--quantization",
        "kv_cache_dtype": "--kv-cache-dtype",
        "pipeline_parallel_size": "--pipeline-parallel-size",
        "revision": "--revision",           # pin the checkpoint (a commit sha), never "main"
        "tokenizer_revision": "--tokenizer-revision",
    }
    if cfg.get("revision") and not cfg.get("tokenizer_revision"):
        cfg = {**cfg, "tokenizer_revision": cfg["revision"]}
    for key, flag in flags.items():
        if cfg.get(key) is not None:
            cmd += [flag, str(cfg[key])]
    for key, flag in (("enable_chunked_prefill", "enable-chunked-prefill"),
                      ("enable_prefix_caching", "enable-prefix-caching"),
                      ("enable_expert_parallel", "enable-expert-parallel")):
        if cfg.get(key) is True:
            cmd.append(f"--{flag}")
        elif cfg.get(key) is False:
            cmd.append(f"--no-{flag}")
    return cmd + list(cfg.get("extra_args", []))


def llamacpp_command(model: str, cfg: dict, port: int) -> list[str]:
    cmd = ["llama-server", "-m", model, "--port", str(port), "--host", "127.0.0.1",
           "-ngl", "999", "--cont-batching", "--metrics",
           "-c", str(cfg.get("ctx", 8192)), "--parallel", str(cfg.get("slots", 16))]
    if int(cfg.get("tp", 1)) > 1:
        # llama.cpp has no tensor parallelism in vLLM's sense; "row" splits matrices across
        # GPUs, "layer" is closer to pipeline parallelism. Recorded, never called "TP".
        cmd += ["--split-mode", cfg.get("split_mode", "layer")]
    return cmd + list(cfg.get("extra_args", []))


def http_get(url: str, timeout: float = 5.0) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (local URL)
            return r.status, r.read()
    except Exception:  # noqa: BLE001 -- any failure means "not healthy yet"
        return 0, b""


def wait_healthy(base_url: str, timeout_s: float, proc: subprocess.Popen | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before becoming healthy")
        status, _ = http_get(base_url.rstrip("/") + "/health")
        if status == 200:
            return
        time.sleep(2)
    raise TimeoutError(f"server at {base_url} not healthy after {timeout_s:.0f}s")


class Server:
    """Context manager. ``external`` = an already running endpoint (k8s, compose)."""

    def __init__(self, engine: str, model: str, cfg: dict, log_path: Path,
                 port: int = 8000, prefix: str = "", external: str | None = None,
                 startup_timeout_s: float = 1800):
        self.engine, self.model, self.cfg = engine, model, cfg
        self.log_path, self.port, self.prefix = log_path, port, prefix
        self.external = external
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen | None = None
        self.command: list[str] = []

    @property
    def base_url(self) -> str:
        return self.external or f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "Server":
        if self.external:
            wait_healthy(self.base_url, 60)
            return self
        build = vllm_command if self.engine == "vllm" else llamacpp_command
        self.command = shlex.split(self.prefix) + build(self.model, self.cfg, self.port)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(self.command, stdout=self._log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=os.environ.copy())
        wait_healthy(self.base_url, self.startup_timeout_s, self.proc)
        return self

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)   # whole group: TP worker processes too
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        if self.proc:
            self._log.close()

    def version_info(self) -> dict:
        if self.engine == "vllm":
            status, body = http_get(self.base_url + "/version")
            return {"vllm_version": body.decode(errors="replace").strip()} if status == 200 else {}
        status, body = http_get(self.base_url + "/props")
        return {"llamacpp_props_bytes": len(body)} if status == 200 else {}
