"""Hardware / software / provenance metadata attached to every result file.

Results are meant to be published, so nothing identifying the machine's network location
is recorded: the hostname is stored as a short hash, which is enough to tell runs on the
same node apart.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str], timeout: float = 20) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except (subprocess.SubprocessError, OSError):
        return None


def git_info() -> dict:
    commit = _run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])
    dirty = _run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])
    return {"commit": commit, "dirty": bool(dirty)}


def gpu_info() -> dict:
    nv = _run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,pci.bus_id,"
               "clocks.max.sm,clocks.max.mem,power.limit", "--format=csv,noheader"])
    if nv is not None:
        cuda = _run(["nvidia-smi"])
        cuda_ver = None
        if cuda and "CUDA Version:" in cuda:
            cuda_ver = cuda.split("CUDA Version:")[1].split()[0]
        return {"vendor": "nvidia", "gpus": nv.splitlines(), "cuda_driver_api": cuda_ver,
                "topology": _run(["nvidia-smi", "topo", "-m"])}
    rocm = _run(["rocm-smi", "--showproductname", "--csv"])
    if rocm is not None:
        ver = None
        p = Path("/opt/rocm/.info/version")
        if p.exists():
            ver = p.read_text().strip()
        return {"vendor": "amd", "gpus": rocm.splitlines(), "rocm_version": ver,
                "topology": _run(["rocm-smi", "--showtopo"])}
    return {"vendor": None}


def cpu_info() -> dict:
    lscpu = _run(["lscpu"])
    model = None
    if lscpu:
        for line in lscpu.splitlines():
            if line.startswith("Model name:"):
                model = line.split(":", 1)[1].strip()
    return {"model": model or platform.processor(), "logical_cpus": os.cpu_count(),
            "numa": _run(["numactl", "--hardware"])}


def python_packages() -> dict:
    out = {}
    for name in ("vllm", "torch", "aiohttp", "numpy"):
        try:
            from importlib.metadata import version
            out[name] = version(name)
        except Exception:  # noqa: BLE001 -- not installed in the client env is fine
            out[name] = None
    return out


def collect(extra: dict | None = None) -> dict:
    meta = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "host_id": hashlib.sha256(socket.gethostname().encode()).hexdigest()[:12],
        "os": {"system": platform.system(), "release": platform.release(),
               "kernel": platform.version()},
        "python": sys.version.split()[0],
        "packages": python_packages(),
        "repo": git_info(),
        "container_base_image": os.environ.get("PERFLAB_BASE_IMAGE"),
        "cpu": cpu_info(),
        "gpu": gpu_info(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    if extra:
        meta.update(extra)
    return meta
