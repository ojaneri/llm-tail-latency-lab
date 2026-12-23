import unittest

from benchmarks import knee


def roofline(levels, k, s1=10.0, s2=1.0):
    return [(b, s1 * min(b, k) + s2 * max(b - k, 0)) for b in levels]


GRID = [1, 4, 16, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128]


class LocateKneeTest(unittest.TestCase):
    def test_recovers_a_sharp_knee(self):
        res = knee.locate_knee(roofline(GRID, 70))
        self.assertTrue(res["located"])
        self.assertAlmostEqual(res["k"], 70, delta=1)

    def test_straight_line_is_not_a_knee(self):
        res = knee.locate_knee([(b, 10.0 * b) for b in GRID])
        self.assertFalse(res["located"])

    def test_knee_at_the_edge_is_not_located(self):
        res = knee.locate_knee(roofline([1, 4, 16, 32, 64], 60))
        self.assertFalse(res["located"])


class VerdictTest(unittest.TestCase):
    def test_pass_inside_tolerance(self):
        self.assertEqual(knee.verdict(roofline(GRID, 70), 80)["verdict"], "PASS")

    def test_fail_outside_tolerance(self):
        self.assertTrue(knee.verdict(roofline(GRID, 110), 80)["verdict"].startswith("FAIL"))

    def test_no_knee_fails(self):
        self.assertEqual(knee.verdict([(b, 10.0 * b) for b in GRID], 80)["verdict"],
                         "FAIL (no knee located)")

    def test_coarse_grid_is_not_a_test(self):
        coarse = [1, 4, 16, 32, 64, 96, 128]   # the grid of sweep 01
        self.assertTrue(knee.verdict(roofline(coarse, 70), 80)["verdict"].startswith("NOT A TEST"))


class GridTest(unittest.TestCase):
    def test_fine_grid_ok(self):
        self.assertTrue(knee.grid_ok(GRID, 80))

    def test_grid_must_cover_both_ends(self):
        self.assertFalse(knee.grid_ok([40, 50, 60, 70, 80, 90, 100], 80))


if __name__ == "__main__":
    unittest.main()
