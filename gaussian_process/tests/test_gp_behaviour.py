"""AC2: band behaviour, truth accuracy and calibration."""
import unittest

import numpy as np

from engine import gp, simulate


class TestBand(unittest.TestCase):
    """AC2 band behaviour on seed-42 data."""

    def setUp(self):
        self.temps = np.array([300.0, 320.0, 340.0, 380.0, 400.0])
        self.rates = simulate.true_rate(self.temps) + 0.02
        self.u, self.y, self.m, self.s = gp.standardise(self.temps, self.rates)
        self.grid = gp.grid_u()

    def _sd_at(self, T):
        _, sd, _ = gp.posterior(self.u, self.y, np.array([gp.temp_to_u(T)]), 30.0, 0.1 / self.s)
        return float(sd[0])

    def test_tc_eng_03_sd_lower_at_points_than_gap(self):
        """AC2: T-ENG-03 sd at measured T below sd at midpoint of widest gap."""
        self.assertLess(self._sd_at(320.0), self._sd_at(360.0))

    def test_tc_eng_04_extrapolation_above_interior(self):
        """AC2: T-ENG-04 extrapolation sd exceeds interior sd."""
        self.assertGreater(self._sd_at(270.0), self._sd_at(340.0))

    def test_tc_eng_05_new_point_cuts_sd(self):
        """AC2: T-ENG-05 measurement at argmax sd cuts sd there by at least 30%."""
        _, sd, _ = gp.posterior(self.u, self.y, self.grid, 30.0, 0.1 / self.s)
        idx = int(np.argmax(sd))
        before = sd[idx]
        after = gp.sd_after(self.u, self.grid, self.grid[idx], 30.0, 0.1 / self.s)[idx]
        self.assertLessEqual(after, 0.7 * before)

    def test_tc_sci_04_band_behaviour(self):
        """AC2: T-SCI-04 same structure as above, with the band check."""
        self.assertLess(self._sd_at(300.0), self._sd_at(350.0))
        self.assertGreater(self._sd_at(265.0), self._sd_at(340.0))

    def test_tc_eng_06_draws_reproducible_and_mean(self):
        """AC5: T-ENG-06 same seed gives identical draws; mean of many draws near posterior mean."""
        mean, sd, cov = gp.posterior(self.u, self.y, self.grid, 30.0, 0.1 / self.s)
        a = gp.draw(mean, cov, 5, 7)
        b = gp.draw(mean, cov, 5, 7)
        self.assertTrue(np.array_equal(a, b))
        many = gp.draw(mean, cov, 2000, 11)
        band_sd = np.clip(sd, 1e-12, None)
        self.assertTrue(np.all(np.abs(many.mean(axis=0) - mean) <= 0.05 * band_sd + 1e-9))

    def test_tc_eng_07_suggest_is_argmax(self):
        """AC5: T-ENG-07 suggest returns the temperature of the largest sd."""
        _, sd, _ = gp.posterior(self.u, self.y, self.grid, 30.0, 0.1 / self.s)
        expected = gp.u_to_temp(self.grid[int(np.argmax(sd))])
        self.assertAlmostEqual(gp.suggest(self.u, self.grid, 30.0, 0.1 / self.s), expected)

    def test_tc_sci_02_truth_error_known_truth(self):
        """AC1: T-SCI-02 noise 0.02, 12 even points, length 30-60 K: mean error at most 5% of range."""
        temps, rates = simulate.seeded_points(12, seed=3)
        rates = simulate.true_rate(temps) + np.random.default_rng(3).normal(0, 0.02, 12)
        u, y, m, s = gp.standardise(temps, rates)
        grid_T = gp.grid_temps()
        for length in (30.0, 45.0, 60.0):
            mean, _, _ = gp.posterior(u, y, gp.grid_u(), length, 0.02 / s)
            mean_rate = mean * s + m
            err = np.max(np.abs(mean_rate - simulate.true_rate(grid_T)))
            self.assertLessEqual(err, 0.05 * (simulate.true_rate(400.0) - simulate.true_rate(280.0)))

    def test_tc_sci_03_calibration_over_seeds(self):
        """AC1: T-SCI-03 coverage at least 70% for at least 70% of 20 seeds."""
        good = 0
        for seed in range(20):
            temps, rates = simulate.seeded_points(8, seed=seed)
            rates = simulate.true_rate(temps) + np.random.default_rng(seed).normal(0, 0.1, 8)
            u, y, m, s = gp.standardise(temps, rates)
            mean, sd, _ = gp.posterior(u, y, gp.grid_u(), 30.0, 0.1 / s)
            mean_rate = mean * s + m
            sd_rate = sd * s
            grid_T = gp.grid_temps()
            inside = (grid_T >= temps.min()) & (grid_T <= temps.max())
            truth = simulate.true_rate(grid_T)
            covered = np.abs(truth - mean_rate) <= 2 * sd_rate
            if np.mean(covered[inside]) >= 0.7:
                good += 1
        self.assertGreaterEqual(good / 20.0, 0.7)


if __name__ == "__main__":
    unittest.main()
