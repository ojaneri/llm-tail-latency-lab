"""End-to-end: run_sweep against the fake server -> summarize -> plot. Needs the runtime
requirements (aiohttp, pyyaml, matplotlib); skipped if they are not installed."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    import aiohttp  # noqa: F401
    import matplotlib  # noqa: F401
    import yaml
    DEPS = True
except ImportError:
    DEPS = False

from tests import fake_server


@unittest.skipUnless(DEPS, "runtime requirements not installed")
class PipelineTest(unittest.TestCase):
    def test_sweep_summarize_plot(self):
        from benchmarks import plot_results, run_sweep, summarize

        srv, url = fake_server.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                evalf = tmp / "eval.txt"
                evalf.write_text("lorem ipsum " * 2000)
                sweep = {
                    "name": "smoke", "engine": "vllm", "model": "fake", "seed": 0,
                    "server": {"tp": [1], "quant": ["bf16"]},
                    "quant_variants": {"bf16": {"dtype": "bfloat16"}},
                    "workloads": [{"name": "tiny", "input": {"dist": "fixed", "mean": 64},
                                   "output": {"dist": "fixed", "mean": 8}}],
                    "load": {"mode": "poisson", "values": [200]},
                    "requests_per_point": 700, "warmup_requests": 10, "repetitions": 1,
                    "slo": {"ttft_ms": 1000, "tpot_ms": 50},
                    "accuracy": {"eval_file": str(evalf), "chunks": 2, "chunk_chars": 400,
                                 "greedy_tokens": 4},
                }
                cfg = tmp / "sweep.yaml"
                cfg.write_text(yaml.safe_dump(sweep))
                rc = run_sweep.main(["--config", str(cfg), "--out", str(tmp), "--external", url])
                self.assertEqual(rc, 0)

                d = tmp / "smoke"
                cell = json.loads(next(p for p in d.glob("tp1-*.json")
                                       if not p.name.endswith("accuracy.json")).read_text())
                s = cell["summary"]
                self.assertEqual(s["errors"], 0)
                self.assertEqual(s["requests"], 700)
                self.assertGreater(s["tpot_ms"]["p50"], 1.0)     # fake decode delay is 2 ms
                self.assertIsNotNone(s["tpot_ms"]["p99_ci"])  # n=700 >= min_samples(99)=563
                self.assertIn("metadata", cell)
                sm = cell["server_metrics"]               # /metrics scraped over the cell
                self.assertGreaterEqual(sm["scrapes"], 2)
                self.assertEqual(sm["counters"]["vllm:generation_tokens_total"], 700 * 8)
                self.assertIn("max_running", sm["derived"])

                self.assertEqual(summarize.main([str(d)]), 0)
                self.assertIn("1.00 (ref)", (d / "summary.md").read_text(encoding="utf-8"))
                self.assertEqual(plot_results.main([str(d)]), 0)
                self.assertTrue((d / "plots" / "latency_throughput_tiny.png").exists())
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
