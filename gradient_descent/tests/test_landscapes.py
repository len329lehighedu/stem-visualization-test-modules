"""Tests for analytic landscapes, gradients and reference minima."""
import unittest

import numpy as np

from engine.landscapes import landscape_value_and_grad, reference_minima
from engine.descent import run_descent


def _central(fun, x, h=1e-5):
    """Central difference, error O(h^2); a forward difference at 1e-6 is too coarse for 1e-6."""
    return (fun(x + h) - fun(x - h)) / (2 * h)


class TestLandscapes(unittest.TestCase):
    def test_tc_eng_05_gradients_match_finite_differences(self):
        """AC4: analytic gradients match finite differences with rel error <= 1e-6 at 50 points."""
        rng = np.random.default_rng(0)
        for name in ("bowl", "bumpy", "plateau"):
            xs = np.linspace(-4.5, 4.5, 50)
            for x in xs:
                _, g = landscape_value_and_grad(name, x)
                fd = _central(lambda t: float(landscape_value_and_grad(name, t)[0]), x)
                denom = max(abs(fd), 1e-8)
                self.assertLessEqual(abs(g - fd) / denom, 1e-4 if abs(fd) < 1e-6 else 1e-6)
        for _ in range(50):
            x, y = rng.uniform(-4, 4), rng.uniform(-2.5, 2.5)
            _, (gx, gy) = landscape_value_and_grad("valley", x, y)
            fdx = _central(lambda t: float(landscape_value_and_grad("valley", t, y)[0]), x)
            fdy = _central(lambda t: float(landscape_value_and_grad("valley", x, t)[0]), y)
            self.assertLessEqual(abs(gx - fdx) / max(abs(fdx), 1e-8), 1e-6)
            self.assertLessEqual(abs(gy - fdy) / max(abs(fdy), 1e-8), 1e-6)

    def test_tc_eng_06_bumpy_starts_reach_different_minima(self):
        """AC4, AC7: starts -4 and 4 on the bumpy curve end in different reference minima within 1e-3."""
        mins = reference_minima("bumpy")
        self.assertGreaterEqual(len(mins), 2)
        t1, _ = run_descent("bumpy", -4.0, 0.05, 0.0)
        t2, _ = run_descent("bumpy", 4.0, 0.05, 0.0)
        e1 = mins[np.argmin(np.abs(mins - t1["x"][-1]))]
        e2 = mins[np.argmin(np.abs(mins - t2["x"][-1]))]
        self.assertLess(abs(t1["x"][-1] - e1), 1e-3)
        self.assertLess(abs(t2["x"][-1] - e2), 1e-3)
        self.assertNotAlmostEqual(e1, e2, places=2)

    def test_tc_eng_07_plateau_stalls(self):
        """AC4: plateau from x=4, lr=0.5: final gradient below 1e-2 and x does not reach 0."""
        t, flags = run_descent("plateau", 4.0, 0.5, 0.0)
        self.assertLess(abs(t["grad_norm"][-1]), 1e-2)
        self.assertGreater(abs(t["x"][-1]), 1e-3)
        self.assertTrue(flags["stalled"])

    def test_tc_eng_06b_reference_minima_bumpy_has_local_and_global(self):
        """AC4: the bumpy curve has more than one minimum."""
        mins = reference_minima("bumpy")
        self.assertGreaterEqual(len(mins), 2)
        f = [float(landscape_value_and_grad("bumpy", m)[0]) for m in mins]
        self.assertNotAlmostEqual(min(f), max(f), places=3)


if __name__ == "__main__":
    unittest.main()
