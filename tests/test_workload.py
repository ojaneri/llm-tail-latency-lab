import statistics
import unittest

from benchmarks.workload import arrival_offsets, make_requests


class WorkloadTest(unittest.TestCase):
    def test_deterministic_for_same_seed(self):
        w = {"input": {"dist": "uniform", "min": 10, "max": 50}, "output": {"dist": "fixed", "mean": 8}}
        a = make_requests(w, 20, seed=3)
        b = make_requests(w, 20, seed=3)
        self.assertEqual([r.prompt_tokens for r in a], [r.prompt_tokens for r in b])

    def test_fixed_lengths_are_exact(self):
        w = {"input": {"dist": "fixed", "mean": 4096}, "output": {"dist": "fixed", "mean": 64}}
        for r in make_requests(w, 5, seed=0):
            self.assertEqual(r.input_len, 4096)
            self.assertEqual(r.output_len, 64)

    def test_shared_prefix_is_shared(self):
        w = {"shared_prefix": 16, "input": {"dist": "fixed", "mean": 40},
             "output": {"dist": "fixed", "mean": 4}}
        reqs = make_requests(w, 3, seed=0)
        self.assertEqual(reqs[0].prompt_tokens[:16], reqs[2].prompt_tokens[:16])
        self.assertNotEqual(reqs[0].prompt_tokens[16:], reqs[2].prompt_tokens[16:])

    def test_lognormal_mean_and_clamp(self):
        w = {"input": {"dist": "lognormal", "mean": 1000, "sigma": 0.5, "min": 1, "max": 10**6},
             "output": {"dist": "fixed", "mean": 1}}
        lens = [r.input_len for r in make_requests(w, 4000, seed=1)]
        self.assertAlmostEqual(statistics.mean(lens) / 1000, 1.0, delta=0.05)

    def test_text_prompts_keep_lengths_and_come_from_corpus(self):
        w = {"shared_prefix": 16, "input": {"dist": "lognormal", "mean": 60, "sigma": 0.5,
                                            "min": 20, "max": 200},
             "output": {"dist": "lognormal", "mean": 10, "sigma": 0.5, "min": 1, "max": 50}}
        corpus = list(range(5000, 5000 + 3000))          # a fake tokenized corpus
        rnd = make_requests(w, 50, seed=4)
        txt = make_requests(w, 50, seed=4, corpus_tokens=corpus)
        self.assertEqual([(r.input_len, r.output_len) for r in rnd],
                         [(r.input_len, r.output_len) for r in txt])
        for r in txt:
            self.assertEqual(r.prompt_tokens[:16], corpus[:16])
            body = r.prompt_tokens[16:]
            start = corpus.index(body[0])
            self.assertGreaterEqual(start, 16)
            self.assertEqual(body, corpus[start:start + len(body)])
        self.assertEqual([r.prompt_tokens for r in txt],
                         [r.prompt_tokens for r in make_requests(w, 50, seed=4, corpus_tokens=corpus)])

    def test_poisson_rate(self):
        off = arrival_offsets(5000, rate_rps=10.0, seed=0)
        self.assertAlmostEqual(len(off) / off[-1], 10.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()


def test_prefix_pool_gives_distinct_prefixes_shared_by_warmup():
    wl = {"shared_prefix": 32, "prefix_pool": 4,
          "input": {"dist": "fixed", "mean": 40}, "output": {"dist": "fixed", "mean": 8}}
    warm, meas = make_requests(wl, 4, seed=1), make_requests(wl, 8, seed=2)
    pre = [tuple(r.prompt_tokens[:32]) for r in meas]
    assert len(set(pre[:4])) == 4 and pre[:4] == pre[4:]
    assert pre[:4] == [tuple(r.prompt_tokens[:32]) for r in warm]
    assert warm[0].prompt_tokens[32:] != meas[0].prompt_tokens[32:]
    assert all(r.input_len == 40 for r in meas)


def test_no_prefix_pool_is_unchanged():
    wl = {"shared_prefix": 8, "input": {"dist": "fixed", "mean": 16},
          "output": {"dist": "fixed", "mean": 8}}
    a = make_requests(wl, 3, seed=5)
    assert len({tuple(r.prompt_tokens[:8]) for r in a}) == 1
    assert [r.prompt_tokens for r in a] == [r.prompt_tokens for r in make_requests({**wl, "prefix_pool": 0}, 3, seed=5)]
