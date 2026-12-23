"""Synthetic workloads with controlled input/output token lengths.

Prompts are random token IDs sent as a token array, so the input length is exact and
independent of any tokenizer. Output length is forced with ``ignore_eos`` (+ ``min_tokens``
on vLLM), so decode work is exact too. The text is meaningless on purpose: this measures
the serving system, not the model. Quality is measured separately (accuracy.py).

Opt-in text prompts (``prompt_source: {kind: text, ...}`` in the workload spec): the same
lengths, drawn from the same RNG sequence, but the token IDs are cut from a tokenized real
corpus instead. Needed where the *content* of the prompt changes the measured system, as
with n-gram speculative decoding (journal 04). Without the key, behaviour is unchanged.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

# Token IDs drawn from this range are ordinary vocabulary entries for Llama-3, Qwen2.5 and
# Mixtral tokenizers (all have vocab >= 32k; special tokens sit at the top or bottom).
TOKEN_ID_RANGE = (1000, 20000)


@dataclass(frozen=True)
class Request:
    idx: int
    prompt_tokens: list[int] = field(repr=False)
    output_len: int

    @property
    def input_len(self) -> int:
        return len(self.prompt_tokens)


def sample_length(spec: dict, rng: random.Random) -> int:
    """Draw one length from a spec: fixed | uniform | lognormal, clamped to [min, max]."""
    dist = spec.get("dist", "fixed")
    lo = int(spec.get("min", 1))
    hi = int(spec.get("max", 10**7))
    if dist == "fixed":
        n = int(spec["mean"])
    elif dist == "uniform":
        n = rng.randint(int(spec["min"]), int(spec["max"]))
    elif dist == "lognormal":
        sigma = float(spec.get("sigma", 0.5))
        mu = math.log(float(spec["mean"])) - sigma**2 / 2  # so that E[n] == mean
        n = int(round(rng.lognormvariate(mu, sigma)))
    else:
        raise ValueError(f"unknown length distribution: {dist!r}")
    return max(lo, min(hi, n))


def make_requests(workload: dict, n: int, seed: int,
                  corpus_tokens: list[int] | None = None) -> list[Request]:
    """Build ``n`` requests for a workload spec. Same (workload, n, seed) -> same requests.

    ``shared_prefix`` tokens (optional) are identical across all requests, to exercise
    prefix caching; they count toward the input length.

    ``prefix_pool: N`` (optional) replaces that single prefix by N distinct ones of the same
    length; request ``i`` uses prefix ``i % N``. The pool does not depend on ``seed``, so the
    warm-up fills the cache with the prefixes the measured requests use. With N >= the
    concurrency, requests in flight share no KV blocks and each one's KV must be read.

    With ``corpus_tokens`` (a tokenized text, see ``load_corpus_tokens``) the prompt IDs come
    from the corpus: the prefix is the corpus's first ``shared_prefix`` tokens, each body a
    passage at an offset drawn from a separate RNG. The length RNG makes exactly the same
    calls as in the random case, so request ``i`` has the same input and output length in
    both. Passages may overlap each other; they never overlap the prefix span.
    """
    rng = random.Random(seed)
    lo, hi = TOKEN_ID_RANGE
    prefix_len = int(workload.get("shared_prefix", 0))
    prefix = [rng.randrange(lo, hi) for _ in range(prefix_len)]
    if corpus_tokens is not None:
        if len(corpus_tokens) < 2 * prefix_len + 1:
            raise ValueError("corpus too short for the shared prefix")
        text_rng = random.Random(seed ^ 0x7E47)
        prefix = list(corpus_tokens[:prefix_len])
        pool = corpus_tokens[prefix_len:]
    pool_n = int(workload.get("prefix_pool", 0))
    prefixes = [prefix]
    if pool_n:
        if corpus_tokens is not None:
            raise ValueError("prefix_pool is only implemented for random-token prompts")
        pool_rng = random.Random(0x9001)
        prefixes = [[pool_rng.randrange(lo, hi) for _ in range(prefix_len)] for _ in range(pool_n)]
    out = []
    for i in range(n):
        in_len = sample_length(workload["input"], rng)
        out_len = sample_length(workload["output"], rng)
        body = [rng.randrange(lo, hi) for _ in range(max(0, in_len - prefix_len))]
        if corpus_tokens is not None:
            if len(body) > len(pool):
                raise ValueError(f"corpus pool ({len(pool)} tokens) shorter than a body ({len(body)})")
            start = text_rng.randrange(0, len(pool) - len(body) + 1)
            body = list(pool[start:start + len(body)])
        out.append(Request(idx=i, prompt_tokens=prefixes[i % len(prefixes)] + body, output_len=out_len))
    return out


def load_corpus_tokens(source: dict, model: str, revision: str | None) -> list[int]:
    """Tokenize ``source['file']`` (from ``skip_chars`` on) with the served model's tokenizer.

    ``sha256`` in the spec is checked against the file, so a cell always records which text
    its prompts came from. ``skip_chars`` keeps the prompts clear of text used elsewhere
    (the accuracy check reads the start of the same file).
    """
    if source.get("kind") != "text":
        raise ValueError(f"unknown prompt_source kind: {source.get('kind')!r}")
    raw = Path(source["file"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if source.get("sha256") and source["sha256"] != digest:
        raise ValueError(f"{source['file']}: sha256 {digest} != expected {source['sha256']}")
    text = raw.decode("utf-8")[int(source.get("skip_chars", 0)):]
    from transformers import AutoTokenizer   # only needed for text workloads
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    return tok(text, add_special_tokens=False)["input_ids"]


def arrival_offsets(n: int, rate_rps: float, seed: int) -> list[float]:
    """Open-loop Poisson arrivals: send-time offsets in seconds from t0."""
    rng = random.Random(seed ^ 0x5EED)
    t, out = 0.0, []
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rate_rps)
    return out
