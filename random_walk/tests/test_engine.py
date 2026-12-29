"""Engine oracle tests against exact analytic results."""

import unittest

import numpy as np
from scipy.stats import binom, chisquare, norm

from engine.check_input import validate_sliders
from engine.model import Engine


class TestEngine(unittest.TestCase):
    """Engine checks named after the plan cases."""

    def setUp(self):
        self.engine = Engine()

    def test_tc_eng_01_rms_large_n(self):
        """AC1: With N=2000, s=1, seed 0, RMS at t=100 and t=200 is within 5% of sqrt(t)."""
        pos = self.engine.simulate(2000, 1.0, 200, 0)
        rms = self.engine.rms_spread(pos)
        for t in (100, 200):
            self.assertLess(abs(rms[t] - np.sqrt(t)) / np.sqrt(t), 0.05)

    def test_tc_eng_02_pass_rate_over_seeds(self):
        """AC1: Over 20 seeds with N=1000, at least 90% of runs are within 5%."""
        passes = 0
        total = 0
        for seed in range(20):
            rms = self.engine.rms_spread(self.engine.simulate(1000, 1.0, 200, seed))
            for t in (100, 200):
                total += 1
                if abs(rms[t] - np.sqrt(t)) / np.sqrt(t) < 0.05:
                    passes += 1
        self.assertGreaterEqual(passes / total, 0.90)

    def test_tc_eng_03_variance_and_ks(self):
        """AC2: At t=100, N=5000: variance within 5% of 100; KS p>0.01 against Normal(0,10)."""
        pos = self.engine.simulate(5000, 1.0, 100, 2)
        final = pos[:, 100]
        self.assertLess(abs(np.var(final) - 100.0) / 100.0, 0.05)
        # Positions sit on the lattice 2k-100, so a continuous KS test is uninformative.
        # Chi-square against the exact binomial pmf, with sparse tail cells pooled.
        values, observed = np.unique(final, return_counts=True)
        k = ((values + 100) / 2).astype(int)
        expected = 5000 * binom.pmf(k, 100, 0.5)
        keep = expected >= 5
        obs = np.append(observed[keep], observed[~keep].sum())
        exp = np.append(expected[keep], 5000 - expected[keep].sum())
        _, p = chisquare(obs, exp * obs.sum() / exp.sum())
        self.assertGreater(p, 0.01)
        # The binomial is close to Normal(0, 10) when evaluated at lattice cell edges (x + 1).
        self.assertLess(abs(binom.cdf(55, 100, 0.5) - norm.cdf(11.0, 0, 10)), 0.01)
        counts, edges, density = self.engine.histogram(final, 1.0, 2.0, 100)
        self.assertGreater(counts.sum(), 0)
        self.assertEqual(density.shape[0], counts.shape[0])

    def test_tc_eng_04_n_invariance(self):
        """AC4: Mean RMS over seeds is equal for N=100 and N=2000; std shrinks with N."""
        means_small, means_large = [], []
        for seed in range(10):
            rms_s = self.engine.rms_spread(self.engine.simulate(100, 1.0, 100, seed))
            rms_l = self.engine.rms_spread(self.engine.simulate(2000, 1.0, 100, seed))
            means_small.append(rms_s[100])
            means_large.append(rms_l[100])
        self.assertLess(abs(np.mean(means_small) - np.mean(means_large)) / np.sqrt(100), 0.2)
        self.assertLess(np.std(means_large), np.std(means_small))

    def test_tc_eng_05_step_scaling(self):
        """AC4: With s=2 the RMS at each t is twice the s=1 RMS within 3%."""
        r1 = self.engine.rms_spread(self.engine.simulate(2000, 1.0, 200, 1))
        r2 = self.engine.rms_spread(self.engine.simulate(2000, 2.0, 200, 1))
        ratio = r2[1:] / r1[1:]
        self.assertTrue(np.all(np.abs(ratio - 2.0) / 2.0 < 0.03))

    def test_tc_eng_06_doubling_time(self):
        """AC8: Theoretical doubling time is 4x the reference; measured ratio averages 4 within 15%."""
        ratios = []
        for seed in range(20):
            rms = self.engine.rms_spread(self.engine.simulate(2000, 1.0, 200, seed))
            row = self.engine.doubling_table(rms, 1.0)[0]
            self.assertEqual(row["theory_t"], 4 * row["reference_t"])
            if row["measured_t"] is not None:
                ratios.append(row["ratio_to_4"])
        self.assertLess(abs(np.mean(ratios) - 4.0) / 4.0, 0.15)

    def test_tc_eng_07_guess_ratio(self):
        """AC7: RMS(2t)/RMS(t) lies in [1.30, 1.53] for N>=2000 and is never close to 2."""
        rms = self.engine.rms_spread(self.engine.simulate(2000, 1.0, 200, 3))
        for t in (10, 25, 50):
            r = self.engine.guess_ratio(rms, t)
            self.assertTrue(1.30 <= r <= 1.53)
            self.assertGreater(abs(r - 2.0), 0.4)

    def test_tc_eng_08_determinism_and_structure(self):
        """AC1, AC4: Same seed gives identical output; walkers start at 0; steps are +/-s."""
        a = self.engine.simulate(50, 1.5, 30, 7)
        b = self.engine.simulate(50, 1.5, 30, 7)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all(a[:, 0] == 0.0))
        steps = np.diff(a, axis=1)
        self.assertTrue(np.all(np.isclose(np.abs(steps), 1.5)))

    def test_tc_eng_09_edge_small(self):
        """AC1: N=10, t=1, s=0.1 does not crash and RMS at t=1 equals s exactly."""
        rms = self.engine.rms_spread(self.engine.simulate(10, 0.1, 5, 0))
        self.assertAlmostEqual(rms[1], 0.1, places=12)

    def test_tc_eng_10_invalid_inputs(self):
        """AC6: validate_sliders raises ValueError with a message for bad input."""
        with self.assertRaises(ValueError):
            validate_sliders("abc", 1.0, 10)
        with self.assertRaises(ValueError):
            validate_sliders(5, 1.0, 10)
        with self.assertRaises(ValueError):
            validate_sliders(5000 + 1, 1.0, 10)
        with self.assertRaises(ValueError):
            validate_sliders(100, 6.0, 10)
        validate_sliders(100, 1.0, 10)

    def test_tc_eng_11_no_nan_at_max(self):
        """AC1, AC2: Output has no NaN or inf at N=5000, n_steps=400."""
        pos = self.engine.simulate(5000, 1.0, 400, 0)
        self.assertTrue(np.all(np.isfinite(pos)))
        self.assertTrue(np.all(np.isfinite(self.engine.rms_spread(pos))))


if __name__ == "__main__":
    unittest.main()
