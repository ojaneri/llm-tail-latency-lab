"""Quality guard: no speedup is reported without it.

Two checks per server configuration, plus an opt-in third:

1. **Perplexity** on a fixed text file, from prompt log-probabilities returned by the
   OpenAI-compatible completions endpoint (``echo`` + ``logprobs``). Compared against the
   sweep's reference quantization (normally BF16) as a relative delta.
2. **Greedy agreement**: fixed prompts decoded greedily; the fraction of output tokens that
   match the reference configuration's output. Catches failures perplexity averages away.

3. **Decode consistency** (``decode_prompts`` in the config): generate greedily, then score the
   generated tokens with the same server's prefill pass. Decode reads the stored KV cache at
   every step; a prefill that fits in one scheduler step attends to the K and V it has just
   computed. With an intact cache nearly every generated token is also the prefill's top
   choice; a lossy cache lowers that share. Check 1 cannot see KV damage: FP8 KV on an MI300X
   gave exactly the BF16 perplexity while its text was broken (journal 01 sec. 2e).
   It says nothing about quantized weights, which both passes share, nor about contexts longer
   than one prefill step.

This is a *sanity check*, not a benchmark-quality evaluation: it detects broken kernels
and badly degraded quantization. Downstream task accuracy (e.g. lm-eval-harness) is a
separate, slower step recorded in the journal when a claim depends on it.
"""
from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

GREEDY_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Photosynthesis converts light energy into",
    "In 1969, the Apollo 11 mission",
    "The derivative of sin(x) with respect to x is",
    "A hash table resolves collisions by",
    "The three laws of thermodynamics state that",
    "SELECT name, COUNT(*) FROM orders",
]


def _post(url: str, body: dict, timeout: float = 300) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (local URL)
        return json.loads(r.read())


def load_chunks(path: Path, n_chunks: int, chunk_chars: int) -> list[str]:
    text = path.read_text(encoding="utf-8")
    chunks = [text[i:i + chunk_chars] for i in range(0, len(text), chunk_chars)]
    return [c for c in chunks if len(c) > chunk_chars // 2][:n_chunks]


def perplexity(base_url: str, model: str, chunks: list[str]) -> dict:
    url = base_url.rstrip("/") + "/v1/completions"
    nll, n_tok = 0.0, 0
    for chunk in chunks:
        resp = _post(url, {"model": model, "prompt": chunk, "max_tokens": 1, "echo": True,
                           "logprobs": 0, "temperature": 0.0})
        lps = resp["choices"][0]["logprobs"]["token_logprobs"]
        prompt_lps = [x for x in lps[:-1] if x is not None]   # last entry = generated token
        nll -= sum(prompt_lps)
        n_tok += len(prompt_lps)
    if n_tok == 0:
        raise RuntimeError("server returned no prompt log-probabilities")
    return {"ppl": math.exp(nll / n_tok), "tokens": n_tok, "chunks": len(chunks)}


def greedy_outputs(base_url: str, model: str, max_tokens: int) -> list[str]:
    url = base_url.rstrip("/") + "/v1/completions"
    return [_post(url, {"model": model, "prompt": p, "max_tokens": max_tokens,
                        "temperature": 0.0})["choices"][0]["text"] for p in GREEDY_PROMPTS]


def agreement(outputs: list[str], reference: list[str]) -> float:
    """Mean fraction of whitespace tokens equal to the reference, position by position."""
    scores = []
    for a, b in zip(outputs, reference):
        ta, tb = a.split(), b.split()
        if not tb:
            continue
        scores.append(sum(x == y for x, y in zip(ta, tb)) / len(tb))
    return sum(scores) / len(scores) if scores else math.nan


def decode_consistency(base_url: str, model: str, prompts: list[str], max_tokens: int,
                       max_prefill: int) -> dict:
    """Share of greedily generated tokens that the prefill pass also ranks first.

    ``match`` is that share; ``mean_gap`` is the mean of (top log-probability - log-probability
    of the generated token) under the prefill pass, in nats, 0 when they always agree. The first
    generated token is left out because it comes from the prefill itself. ``distinct_4grams``
    is a warning light: text stuck in a loop can agree with itself and still be useless.
    """
    url = base_url.rstrip("/") + "/v1/completions"
    # Explicit penalty: the server may otherwise apply the checkpoint's generation_config
    # (1.05 for Qwen2.5), and penalized greedy tokens are not the model's top choice.
    base = {"model": model, "temperature": 0.0, "repetition_penalty": 1.0}
    gaps: list[float] = []
    grams, n_grams = 0, 0
    for prompt in prompts:
        gen = _post(url, {**base, "prompt": prompt, "max_tokens": max_tokens,
                          "ignore_eos": True, "return_token_ids": True})["choices"][0]
        p_ids, g_ids = gen.get("prompt_token_ids"), gen.get("token_ids")
        if not p_ids or not g_ids:
            raise RuntimeError("server returned no token IDs (return_token_ids unsupported?)")
        if len(p_ids) + len(g_ids) > max_prefill:
            raise RuntimeError(f"{len(p_ids) + len(g_ids)} tokens do not fit in one prefill step "
                               f"of {max_prefill}; later chunks would read the KV cache under test")
        lp = _post(url, {**base, "prompt": p_ids + g_ids, "max_tokens": 1, "echo": True,
                         "logprobs": 1})["choices"][0]["logprobs"]
        for i in range(len(p_ids) + 1, len(p_ids) + len(g_ids)):
            gaps.append(max(lp["top_logprobs"][i].values()) - lp["token_logprobs"][i])
        g4 = [tuple(g_ids[i:i + 4]) for i in range(len(g_ids) - 3)]
        grams, n_grams = grams + len(set(g4)), n_grams + len(g4)
    if not gaps:
        raise RuntimeError("nothing to score")
    return {"match": sum(g <= 0 for g in gaps) / len(gaps), "mean_gap": sum(gaps) / len(gaps),
            "tokens": len(gaps), "prompts": len(prompts),
            "distinct_4grams": grams / n_grams if n_grams else None}


def decode_prompts(path: Path, n: int, chars: int, skip_chars: int) -> list[str]:
    """``n`` passages of the eval file, spread over the part after ``skip_chars``."""
    text = path.read_text(encoding="utf-8")[skip_chars:]
    if len(text) < n * chars:
        raise ValueError(f"{path}: {len(text)} characters left, {n * chars} needed")
    step = len(text) // n
    return [text[i * step:i * step + chars] for i in range(n)]


def run_checks(engine: str, base_url: str, model: str, cfg: dict) -> dict:
    if engine != "vllm":
        return {"status": "not_measured",
                "reason": "llama.cpp server exposes no prompt log-probs via /v1/completions; "
                          "run llama-perplexity on the same GGUF and record it in the journal"}
    out: dict = {"status": "ok"}
    try:
        path = Path(cfg["eval_file"])
        if path.exists():
            out["perplexity"] = perplexity(base_url, model, load_chunks(
                path, int(cfg.get("chunks", 64)), int(cfg.get("chunk_chars", 4000))))
        else:
            out["perplexity"] = None
            out["status"] = "partial"
            out["reason"] = f"eval file {path} missing (scripts/fetch_eval_data.py)"
        out["greedy"] = greedy_outputs(base_url, model, int(cfg.get("greedy_tokens", 32)))
        if cfg.get("decode_prompts"):
            # A failure here leaves the other two checks valid, so it is recorded on its own.
            try:
                out["decode"] = decode_consistency(
                    base_url, model,
                    decode_prompts(path, int(cfg["decode_prompts"]), int(cfg.get("decode_chars", 1500)),
                                   int(cfg.get("decode_skip_chars", 0))),
                    int(cfg.get("decode_tokens", 64)), int(cfg.get("max_prefill") or 2048))
            except Exception as e:  # noqa: BLE001
                out["decode"] = {"error": f"{type(e).__name__}: {e}"}
    except Exception as e:  # noqa: BLE001 -- a failed check marks the cell unverified
        out = {"status": "failed", "reason": f"{type(e).__name__}: {e}"}
    return out
