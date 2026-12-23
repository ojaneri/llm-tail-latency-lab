import math
import random
import unittest

from benchmarks import metrics


class PercentileTest(unittest.TestCase):
    def test_matches_linear_interpolation(self):
        xs = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(metrics.percentile(xs, 50), 2.5)
        self.assertEqual(metrics.percentile(xs, 0), 1.0)
        self.assertEqual(metrics.percentile(xs, 100), 4.0)

    def test_empty_is_nan(self):
        self.assertTrue(math.isnan(metrics.percentile([], 99)))


class QuantileCiTest(unittest.TestCase):
    def test_too_few_samples_gives_no_interval(self):
        self.assertIsNone(metrics.quantile_ci(list(range(50)), 99))

    def test_interval_brackets_the_point_estimate(self):
        rng = random.Random(1)
        xs = sorted(rng.expovariate(1.0) for _ in range(5000))
        lo, hi = metrics.quantile_ci(xs, 99)
        p99 = metrics.percentile(xs, 99)
        self.assertLess(lo, p99)
        self.assertGreater(hi, p99)

    def test_coverage_is_near_nominal(self):
        # True p90 of Exp(1) is ln(10). Over many trials the 95% CI should cover it ~95%.
        true_q = math.log(10)
        rng = random.Random(7)
        covered = 0
        trials = 400
        for _ in range(trials):
            xs = sorted(rng.expovariate(1.0) for _ in range(500))
            lo, hi = metrics.quantile_ci(xs, 90)
            covered += lo <= true_q <= hi
        self.assertGreater(covered / trials, 0.92)

    def test_min_samples_for_p99(self):
        n = metrics.min_samples(99)
        self.assertIsNotNone(metrics.quantile_ci(list(range(n)), 99))
        self.assertIsNone(metrics.quantile_ci(list(range(n - 1)), 99))


class SummarizeTest(unittest.TestCase):
    @staticmethod
    def rec(t_send, ttft_ms, n_out, tpot_ms):
        t_first = t_send + int(ttft_ms * 1e6)
        t_last = t_first + int((n_out - 1) * tpot_ms * 1e6)
        return {"t_send": t_send, "t_first": t_first, "t_last": t_last, "output_len": n_out,
                "input_len": 100, "itl_ms": [tpot_ms] * (n_out - 1), "error": None}

    def test_ttft_tpot_and_slo(self):
        recs = [self.rec(0, 100, 11, 20), self.rec(0, 3000, 11, 20),
                {"t_send": 0, "t_first": None, "error": "http 500"}]
        s = metrics.summarize(recs, {"ttft_ms": 2000, "tpot_ms": 50})
        self.assertEqual(s["errors"], 1)
        self.assertAlmostEqual(s["tpot_ms"]["p50"], 20.0)
        # one of three requests meets both SLOs; the failed one counts as a miss
        self.assertAlmostEqual(s["slo_attainment"], 1 / 3)


if __name__ == "__main__":
    unittest.main()


class SteadySummaryTest(unittest.TestCase):
    def _rec(self, i, ttft_ms):
        t0 = i * 1_000_000_000
        return {"idx": i, "t_send": t0, "t_first": t0 + int(ttft_ms * 1e6),
                "t_last": t0 + int(ttft_ms * 1e6) + 100_000_000, "output_len": 11,
                "input_len": 10, "itl_ms": [10.0] * 10, "error": None}

    def test_first_wave_is_left_out_of_steady(self):
        recs = [self._rec(i, 5000.0 if i < 4 else 100.0) for i in range(40)]
        out = metrics.summarize(recs, {"ttft_ms": 2000, "tpot_ms": 100}, skip_first=4)
        self.assertGreater(out["ttft_ms"]["p99"], 1000)
        self.assertAlmostEqual(out["steady"]["ttft_ms"]["p99"], 100.0, delta=1)
        self.assertEqual(out["steady"]["slo_attainment"], 1.0)
        self.assertEqual(out["steady"]["skipped_first"], 4)

    def test_no_steady_block_for_open_loop(self):
        recs = [self._rec(i, 100.0) for i in range(10)]
        self.assertNotIn("steady", metrics.summarize(recs))
