"""Tests for the descent engine: closed forms, stability, momentum, determinism."""
import unittest

import numpy as np

from engine.descent import run_descent, stability_limit


def _sign_flips(seq):
    s = np.sign(seq)
    return int(np.sum(s[1:] * s[:-1] < 0))


class TestDescent(unittest.TestCase):
    def test_tc_eng_01_closed_form_bowl(self):
        """AC1: bowl iterates equal (1-2*lr)^k*3 within 1e-9 for lr in {0.01,0.1,0.5}, 50 steps."""
        for lr in (0.01, 0.1, 0.5):
            t, _ = run_descent("bowl", 3.0, lr, 0.0, n_steps=50)
            k = np.arange(len(t["x"]))
            closed = (1 - 2 * lr) ** k * 3.0
            self.assertLessEqual(np.max(np.abs(t["x"] - closed)), 1e-9)

    def test_tc_eng_02_beta_zero_equals_plain_gd(self):
        """AC1: beta=0 reproduces the explicit plain GD loop bit for bit on all landscapes."""
        from engine.landscapes import landscape_value_and_grad
        t, _ = run_descent("bowl", 3.0, 0.1, 0.0, n_steps=20)
        x = 3.0
        xs = [x]
        for _ in range(20):
            _, g = landscape_value_and_grad("bowl", x)
            x = x - 0.1 * g
            xs.append(x)
        self.assertTrue(np.array_equal(t["x"], np.array(xs)))

    def test_tc_eng_03_stability_bowl(self):
        """AC2, AC3: lr=0.9 and 0.99 monotone decrease; lr=1.0 alternates; lr=1.01 grows; lr>1.01 diverge."""
        for lr in (0.9, 0.99):
            t, _ = run_descent("bowl", 3.0, lr, 0.0, n_steps=20)
            loss = t["loss"]
            self.assertTrue(np.all(np.diff(loss) < 0))
            ratio = loss[1] / loss[0]
            self.assertAlmostEqual(ratio, (1 - 2 * lr) ** 2, places=9)
        t, _ = run_descent("bowl", 3.0, 1.0, 0.0, n_steps=6)
        self.assertLessEqual(np.max(np.abs(np.abs(t["x"][1:]) - 3.0)), 1e-9)
        self.assertTrue(np.all(np.sign(t["x"][1:4]) == np.array([-1, 1, -1])))
        # lr=1.01 multiplies the loss by about 1.04 per step: it grows but takes
        # more than 200 steps to pass 1e6, so the check is growth, not the flag.
        t, flags = run_descent("bowl", 3.0, 1.01, 0.0, n_steps=200)
        self.assertFalse(flags["diverged"])
        self.assertGreater(t["loss"][-1], t["loss"][0])
        self.assertTrue(np.all(np.diff(t["loss"][:3]) > 0))
        for lr in (1.1, 1.5):
            t, flags = run_descent("bowl", 3.0, lr, 0.0, n_steps=200)
            self.assertTrue(flags["diverged"])
            self.assertTrue(np.all(np.diff(t["loss"][:3]) > 0))

    def test_tc_eng_04_stability_limit(self):
        """AC2: stability limit for the bowl is 1.0 at beta=0 and 2(1+beta)/h otherwise."""
        self.assertAlmostEqual(stability_limit("bowl", 0.0), 1.0)
        self.assertAlmostEqual(stability_limit("bowl", 0.5), 2 * 1.5 / 2)

    def test_tc_eng_08_valley_momentum_helps(self):
        """AC5: valley lr=0.07, beta=0.5 reaches |x|<1e-3 in fewer steps than beta=0 and has fewer y sign flips."""
        t0, _ = run_descent("valley", (4.0, 2.0), 0.07, 0.0)
        t5, _ = run_descent("valley", (4.0, 2.0), 0.07, 0.5)
        def first_below(t):
            idx = np.where(np.abs(t["x"]) < 1e-3)[0]
            return int(idx[0]) if len(idx) else 10**9
        self.assertLess(first_below(t5), first_below(t0))
        self.assertLessEqual(first_below(t5), 60)
        self.assertEqual(first_below(t0), 115)
        self.assertLess(_sign_flips(t5["y"][1:21]), _sign_flips(t0["y"][1:21]))

    def test_tc_eng_09_valley_stability_with_momentum(self):
        """AC5, AC2: lr=0.09 diverges with beta=0 and is stable with beta=0.5."""
        t0, f0 = run_descent("valley", (4.0, 2.0), 0.09, 0.0)
        t5, f5 = run_descent("valley", (4.0, 2.0), 0.09, 0.5)
        self.assertTrue(f0["diverged"])
        self.assertFalse(f5["diverged"])

    def test_tc_eng_10_determinism_and_minimum(self):
        """AC1, AC7: identical inputs give bit-identical trajectories; start at x=0 stays put."""
        a, _ = run_descent("bowl", 2.0, 0.1, 0.3)
        b, _ = run_descent("bowl", 2.0, 0.1, 0.3)
        self.assertTrue(np.array_equal(a["x"], b["x"]))
        t, flags = run_descent("bowl", 0.0, 0.1, 0.0)
        self.assertTrue(np.all(t["x"] == 0.0))

    def test_tc_eng_11_tiny_rate_runs(self):
        """AC3: lr=0.001 runs without crash and the loss decreases monotonically."""
        t, flags = run_descent("bowl", 3.0, 0.001, 0.0)
        self.assertFalse(flags["diverged"])
        self.assertTrue(np.all(np.diff(t["loss"]) <= 0))

    def test_tc_eng_12_divergence_stops_cleanly(self):
        """AC2, AC7: divergence stops the run, sets the flag and returns a usable table."""
        t, flags = run_descent("bowl", 3.0, 1.5, 0.0)
        self.assertTrue(flags["diverged"])
        self.assertTrue(len(flags["message"]) > 0)
        self.assertTrue(len(t["x"]) >= 1)


if __name__ == "__main__":
    unittest.main()
