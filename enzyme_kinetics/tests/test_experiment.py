"""AC2, AC4, AC7: experiment and Monte Carlo tests."""
import unittest

import numpy as np

from engine import experiment


class TestExperiment(unittest.TestCase):
    def test_t_eng_08_repeats_show_uncertainty(self):
        """AC2: noisy repeated estimates differ from truth and from each other."""
        r = experiment.run_repeats(seed=1, n_repeats=20, noise_sd=0.1)
        d = r["direct_km"]
        self.assertGreater(np.std(d), 0)
        self.assertGreater(abs(np.mean(d) - 10.0), 0.0)

    def test_t_eng_10_same_seed_reproduces(self):
        """AC2: same seed gives identical fit outputs and repeat statistics."""
        a = experiment.run_once(7, "spread around Km", 8, 100, 10, 0.08, "multiplicative")
        b = experiment.run_once(7, "spread around Km", 8, 100, 10, 0.08, "multiplicative")
        self.assertEqual(a["direct"]["km"], b["direct"]["km"])
        r1 = experiment.run_repeats(seed=3, n_repeats=10)
        r2 = experiment.run_repeats(seed=3, n_repeats=10)
        np.testing.assert_array_equal(r1["direct_km"], r2["direct_km"])

    def test_t_eng_11_zero_noise_zero_spread(self):
        """AC4: noise 0 gives zero spread for both methods."""
        r = experiment.run_repeats(seed=2, n_repeats=10, noise_sd=0.0)
        self.assertAlmostEqual(r["summary"]["direct"]["km"]["sd"], 0.0, places=6)
        self.assertAlmostEqual(r["summary"]["lb"]["km"]["sd"], 0.0, places=6)

    def test_t_eng_12_repeat_counts(self):
        """AC4: 200 repeats give 200 estimates per method and summary fields."""
        r = experiment.run_repeats(seed=12345, n_repeats=200)
        self.assertEqual(len(r["direct_km"]), 200)
        self.assertEqual(len(r["lb_km"]), 200)
        for key in ("bias", "sd", "rmse", "median"):
            self.assertIn(key, r["summary"]["direct"]["km"])

    def test_t_sci_04_lb_worse_additive(self):
        """AC4: additive 0.05*Vmax, seed 12345, n=8: LB worse than direct in >=80% of 10 batches."""
        wins = 0
        for k in range(10):
            r = experiment.run_repeats(seed=12345 + k, n_repeats=200, n_points=8,
                                       noise_sd=0.05, noise_model="additive")
            s = r["summary"]
            lb_rmse = s["lb"]["km"]["rmse"] if np.isfinite(s["lb"]["km"]["rmse"]) else np.inf
            if lb_rmse > s["direct"]["km"]["rmse"] and abs(s["lb"]["km"]["bias"]) > abs(s["direct"]["km"]["bias"]):
                wins += 1
        self.assertGreaterEqual(wins, 8)

    def test_t_sci_05_lb_worse_multiplicative(self):
        """AC4: multiplicative 0.10: LB Km RMSE worse in >=70% of batches (weaker claim)."""
        wins = 0
        for k in range(10):
            r = experiment.run_repeats(seed=12345 + k, n_repeats=200, n_points=8,
                                       noise_sd=0.10, noise_model="multiplicative")
            s = r["summary"]
            lb_rmse = s["lb"]["km"]["rmse"] if np.isfinite(s["lb"]["km"]["rmse"]) else np.inf
            if lb_rmse > s["direct"]["km"]["rmse"]:
                wins += 1
        self.assertGreaterEqual(wins, 7)

    def test_t_sci_07_low_only_worse_than_spread(self):
        """AC7: low-only design Km RMSE larger than spread-around-Km for direct fit."""
        low = experiment.run_repeats(seed=12345, n_repeats=200, design="low only", noise_sd=0.08)
        spread = experiment.run_repeats(seed=12345, n_repeats=200, design="spread around Km", noise_sd=0.08)
        self.assertGreater(low["summary"]["direct"]["km"]["rmse"],
                           spread["summary"]["direct"]["km"]["rmse"])

    def test_t_sci_06_rmse_rises_with_noise(self):
        """AC4: direct RMSE rises with noise on average across the grid."""
        vals = [experiment.run_repeats(seed=12345, n_repeats=50, noise_sd=s)["summary"]["direct"]["km"]["rmse"]
                for s in (0.0, 0.1, 0.2)]
        self.assertLess(vals[0], vals[-1])

    def test_t_sci_08_reproducibility(self):
        """AC2, AC4: identical outputs for the same seed across run_repeats."""
        a = experiment.run_repeats(seed=12345, n_repeats=30)
        b = experiment.run_repeats(seed=12345, n_repeats=30)
        np.testing.assert_array_equal(a["lb_vmax"], b["lb_vmax"])


if __name__ == "__main__":
    unittest.main()
