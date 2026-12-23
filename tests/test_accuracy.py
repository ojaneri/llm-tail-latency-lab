"""Decode-consistency check and its use in the quality verdict (no GPU, no model)."""
import json

import pytest

from benchmarks import accuracy, summarize
from tests import fake_server


@pytest.fixture
def url():
    srv, u = fake_server.start()
    yield u
    srv.shutdown()


def check(url, **kw):
    args = {"prompts": ["x" * 400] * 3, "max_tokens": 16, "max_prefill": 2048, **kw}
    return accuracy.decode_consistency(url, "fake", **args)


def test_intact_cache_matches_everywhere(url):
    r = check(url)
    assert r["match"] == 1.0 and r["mean_gap"] == 0.0
    assert r["tokens"] == 3 * 15               # first token of each prompt is left out


def test_damaged_cache_is_detected(url, monkeypatch):
    monkeypatch.setattr(fake_server, "BREAK_EVERY", 4)
    r = check(url)
    assert r["match"] == pytest.approx(1 - 4 / 15)
    assert r["mean_gap"] == pytest.approx(1.5 * 4 / 15)


def test_refuses_a_sequence_that_needs_two_prefill_steps(url):
    with pytest.raises(RuntimeError, match="one prefill step"):
        check(url, max_prefill=100)


def test_decode_failure_keeps_the_other_checks(url, tmp_path):
    f = tmp_path / "eval.txt"
    f.write_text("lorem ipsum " * 2000)
    cfg = {"eval_file": str(f), "chunks": 2, "chunk_chars": 400, "decode_prompts": 2}
    assert accuracy.run_checks("vllm", url, "fake", cfg)["decode"]["match"] == 1.0
    out = accuracy.run_checks("vllm", url, "fake", {**cfg, "max_prefill": 10})
    assert out["status"] == "ok" and "error" in out["decode"]
    assert "decode" not in accuracy.run_checks("vllm", url, "fake", {**cfg, "decode_prompts": 0})


def verdict(tmp_path, ref_decode, decode, kv="fp8"):
    pct = {"p50": 1.0, "p99": 1.0}
    for quant, kv_dtype, dec in (("bf16", None, ref_decode), ("kvfp8", kv, decode)):
        cell = {"cell": quant, "server_id": quant,
                "server_config": {"tp": 1, "quant": quant, "kv_cache_dtype": kv_dtype},
                "workload": {"name": "w"}, "load": {"mode": "concurrency", "value": 1},
                "repetition": 0, "gpu_telemetry": {},
                "summary": {"requests": 1, "errors": 0, "output_tokens_per_s": 10.0,
                            "ttft_ms": pct, "tpot_ms": pct, "itl_ms": pct}}
        acc = {"status": "ok", "perplexity": {"ppl": 8.0}, "greedy": ["a b c"]}
        if dec is not None:
            acc["decode"] = dec
        (tmp_path / f"{quant}.json").write_text(json.dumps(cell))
        (tmp_path / f"{quant}.accuracy.json").write_text(json.dumps(acc))
    rows = summarize.rows(tmp_path, "bf16", 0.02, 0.5)
    return next(r for r in rows if r["quant"] == "kvfp8")


def test_kv_arm_is_not_ok_on_perplexity_alone(tmp_path):
    r = verdict(tmp_path, None, None)
    assert r["quality"].startswith("unverified") and r["speedup"].startswith("n/a")
    assert verdict(tmp_path, {"match": 0.99}, {"error": "x"})["quality"].startswith("unverified")


def test_kv_arm_verdict_follows_the_decode_check(tmp_path):
    good = {"match": 0.99, "mean_gap": 0.001}
    assert verdict(tmp_path, good, {"match": 0.97, "mean_gap": 0.01})["quality"] == "ok"
    assert verdict(tmp_path, good, {"match": 0.80, "mean_gap": 0.6})["quality"] == "FAILED"


def test_weight_only_arm_does_not_need_the_decode_check(tmp_path):
    assert verdict(tmp_path, None, None, kv=None)["quality"] == "ok"
    assert verdict(tmp_path, None, None, kv="auto")["quality"] == "ok"
