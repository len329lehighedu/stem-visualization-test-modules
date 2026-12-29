"""AC1: posterior matches an independent reference computation."""
import unittest

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF

from engine import gp, simulate, checks


def _reference(temps, rates, grid_T, length_K, noise_sd):
    """Independent posterior via numpy solve on identically standardised data."""
    u, y, _, _ = gp.standardise(temps, rates)
    u_grid = gp.temp_to_u(grid_T)
    length = length_K / gp.T_SPAN
    s = noise_sd / np.std(rates)
    d_tt = (u[:, None] - u[None, :]) ** 2
    k_tt = np.exp(-d_tt / (2 * length ** 2)) + (s ** 2 + 1e-8) * np.eye(u.size)
    d_gt = (u_grid[:, None] - u[None, :]) ** 2
    k_gt = np.exp(-d_gt / (2 * length ** 2))
    d_gg = (u_grid[:, None] - u_grid[None, :]) ** 2
    k_gg = np.exp(-d_gg / (2 * length ** 2))
    mean = k_gt @ np.linalg.solve(k_tt, y)
    cov = k_gg - k_gt @ np.linalg.solve(k_tt, k_gt.T)
    return mean, np.sqrt(np.clip(np.diag(cov), 0, None))


class TestOracle(unittest.TestCase):
    """AC1 checks against sklearn and a direct solve."""

    def _compare(self, n_points):
        temps, rates = simulate.seeded_points(n_points, seed=42)
        grid_T = gp.grid_temps()
        mean, sd, _ = gp.posterior(*gp.standardise(temps, rates)[:2],
                                   gp.grid_u(), 30.0,
                                   0.1 / np.std(rates))
        mean_ref, sd_ref = _reference(temps, rates, grid_T, 30.0, 0.1)
        tol_mean = np.maximum(0.01 * np.abs(mean_ref), 1e-8)
        tol_sd = np.maximum(0.01 * np.abs(sd_ref), 1e-8)
        self.assertTrue(np.all(np.abs(mean - mean_ref) <= tol_mean + 1e-12))
        self.assertTrue(np.all(np.abs(sd - sd_ref) <= tol_sd + 1e-12))

    def test_tc_eng_01_matches_direct_solve_5_and_12(self):
        """AC1: T-ENG-01 posterior matches direct solve for 5 and 12 points within 1%."""
        self._compare(5)
        self._compare(12)

    def test_tc_eng_02_standardise_maps_ranges(self):
        """AC1: T-ENG-02 standardise maps T to [0,1] and rates to zero mean, unit sd."""
        u, y, mean, sd = gp.standardise([280.0, 400.0], [1.0, 3.0])
        self.assertAlmostEqual(float(u[0]), 0.0)
        self.assertAlmostEqual(float(u[1]), 1.0)
        self.assertAlmostEqual(float(np.mean(y)), 0.0, places=12)
        self.assertAlmostEqual(float(np.std(y)), 1.0, places=12)
        u0, y0, m0, s0 = gp.standardise([], [])
        self.assertEqual((m0, s0), (0.0, 1.0))

    def test_tc_sci_01_sklearn_fixed_kernel(self):
        """AC1: T-SCI-01 sklearn with optimizer=None agrees on identically standardised data."""
        for n in (5, 12):
            temps, rates = simulate.seeded_points(n, seed=42)
            u, y, _, sd_r = gp.standardise(temps, rates)
            length = 30.0 / gp.T_SPAN
            noise_std = 0.1 / sd_r
            kernel = ConstantKernel(1.0, "fixed") * RBF(length, "fixed")
            model = GaussianProcessRegressor(kernel=kernel, alpha=noise_std ** 2 + 1e-8,
                                             optimizer=None, normalize_y=False)
            model.fit(u[:, None], y)
            grid = gp.grid_u()[:, None]
            mean_ref, sd_ref = model.predict(grid, return_std=True)
            mean, sd, _ = gp.posterior(u, y, gp.grid_u(), 30.0, noise_std)
            self.assertTrue(np.allclose(mean, mean_ref, rtol=0.01, atol=1e-8))
            self.assertTrue(np.allclose(sd, sd_ref, rtol=0.01, atol=1e-6))

    def test_tc_sci_06_f10_preset(self):
        """AC3: T-SCI-06 preset 5 K, 0.005 is valid; residuals and band at points."""
        length, noise = 5.0, 0.005
        checks.validate_settings(length, noise)
        for n in (5, 12):
            temps, rates = simulate.seeded_points(n, seed=42)
            u, y, mean_r, sd_r = gp.standardise(temps, rates)
            mean, sd, _ = gp.posterior(u, y, gp.temp_to_u(temps), length, noise / sd_r)
            mean_rate = mean * sd_r + mean_r
            sd_rate = sd * sd_r
            self.assertTrue(np.all(np.abs(mean_rate - rates) <= 0.02))
            self.assertTrue(np.all(2 * sd_rate < 0.03))
            lower, upper = mean_rate - 2 * sd_rate, mean_rate + 2 * sd_rate
            truth = simulate.true_rate(temps)
            outside = (truth < lower) | (truth > upper)
            self.assertGreaterEqual(float(np.mean(outside)), 0.5)


if __name__ == "__main__":
    unittest.main()
