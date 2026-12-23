"""Server-side /metrics scraping: parser, reduction, and a live scrape of the fake server."""
import json
import unittest
import urllib.request

from benchmarks.server_metrics import ServerMetricsMonitor, parse_prometheus
from tests import fake_server

SAMPLE = """\
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="m"} 3.0
# TYPE vllm:num_preemptions counter
vllm:num_preemptions_total{engine="0",model_name="m"} 7.0
vllm:num_preemptions_created{engine="0",model_name="m"} 1.7e9
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{engine="0",le="0.1",model_name="m"} 4.0
vllm:time_to_first_token_seconds_count{engine="0",model_name="m"} 10.0
vllm:time_to_first_token_seconds_sum{engine="0",model_name="m"} 2.5
# TYPE vllm:prefix_cache_queries counter
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 1000.0
# TYPE vllm:prefix_cache_hits counter
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 400.0
garbage line that is not a sample
"""


def bumped(text: str, **delta) -> str:
    out = []
    for line in text.splitlines():
        for name, d in delta.items():
            if line.startswith(name + "{"):
                head, val = line.rsplit(" ", 1)
                line = f"{head} {float(val) + d}"
        out.append(line)
    return "\n".join(out)


class ParseTest(unittest.TestCase):
    def test_types_and_labels(self):
        types, values = parse_prometheus(SAMPLE)
        self.assertEqual(types["vllm:num_requests_waiting"], "gauge")
        self.assertEqual(types["vllm:time_to_first_token_seconds"], "histogram")
        self.assertEqual(values["vllm:num_requests_waiting"], 3.0)   # noise labels dropped
        self.assertEqual(values['vllm:time_to_first_token_seconds_bucket{le="0.1"}'], 4.0)
        self.assertNotIn("garbage", " ".join(values))

    def test_reduction_uses_window_deltas(self):
        mon = ServerMetricsMonitor("http://unused")
        for text in (SAMPLE,
                     bumped(SAMPLE, **{"vllm:num_requests_waiting": 5}),
                     bumped(SAMPLE, **{"vllm:num_preemptions_total": 2,
                                       "vllm:time_to_first_token_seconds_count": 4,
                                       "vllm:time_to_first_token_seconds_sum": 2.0,
                                       "vllm:prefix_cache_queries_total": 100,
                                       "vllm:prefix_cache_hits_total": 25})):
            types, values = parse_prometheus(text)
            mon.types.update(types)
            mon.scrapes.append((0.0, values))
        s = mon.summary()
        self.assertEqual(s["gauges"]["vllm:num_requests_waiting"]["max"], 8.0)
        self.assertEqual(s["counters"]["vllm:num_preemptions_total"], 2.0)
        self.assertNotIn("vllm:num_preemptions_created", s["counters"])
        h = s["histograms"]["vllm:time_to_first_token_seconds"]
        self.assertEqual((h["count"], h["sum"], h["mean"]), (4.0, 2.0, 0.5))
        self.assertAlmostEqual(s["derived"]["prefix_cache_hit_rate"], 0.25)
        self.assertEqual(s["derived"]["preemptions"], 2.0)
        self.assertEqual(s["derived"]["max_waiting"], 8.0)

    def test_unreachable_endpoint_is_recorded_not_fatal(self):
        with ServerMetricsMonitor("http://127.0.0.1:9", interval_s=0.05) as mon:
            pass
        s = mon.summary()
        self.assertEqual(s["scrapes"], 0)
        self.assertGreaterEqual(s["failures"], 2)
        self.assertIn("note", s)


class LiveScrapeTest(unittest.TestCase):
    def test_counts_traffic_during_window(self):
        srv, url = fake_server.start()
        try:
            def complete(n_out):
                body = json.dumps({"prompt": [1] * 32, "max_tokens": n_out, "stream": True}).encode()
                req = urllib.request.Request(url + "/v1/completions", body,
                                             {"Content-Type": "application/json"})
                urllib.request.urlopen(req).read()

            complete(3)                        # before the window: must not be counted
            with ServerMetricsMonitor(url, interval_s=0.05) as mon:
                for _ in range(5):
                    complete(4)
            s = mon.summary()
            self.assertGreaterEqual(s["scrapes"], 2)
            self.assertEqual(s["counters"]["vllm:generation_tokens_total"], 20.0)
            self.assertEqual(s["counters"]["vllm:prompt_tokens_total"], 160.0)
            self.assertEqual(s["histograms"]["vllm:time_to_first_token_seconds"]["count"], 5.0)
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
