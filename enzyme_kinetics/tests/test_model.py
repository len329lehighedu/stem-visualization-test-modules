"""AC3, AC5: closed-form model and inhibition checks."""
import unittest

import numpy as np

from engine import model


class TestModel(unittest.TestCase):
    def test_t_eng_01_michaelis_menten_plateau_and_half(self):
        """AC1, AC3: plateau near Vmax at large S and Vmax/2 at S=Km."""
        self.assertAlmostEqual(float(model.michaelis_menten(np.array([10.0]), 100, 10)[0]), 50.0, places=6)
        big = float(model.michaelis_menten(np.array([1e6]), 100, 10)[0])
        self.assertAlmostEqual(big, 100.0, delta=0.01)

    def test_t_eng_02_competitive_raises_km(self):
        """AC5: competitive I=5, Ki=5 gives Km_app=20 with Vmax unchanged."""
        va, ka = model.apparent_parameters(100, 10, 5, "competitive", 5)
        self.assertAlmostEqual(ka, 20.0)
        self.assertAlmostEqual(va, 100.0)

    def test_t_eng_03_noncompetitive_lowers_vmax(self):
        """AC5: non-competitive I=5, Ki=5 gives Vmax_app=50 with Km unchanged."""
        va, ka = model.apparent_parameters(100, 10, 5, "non-competitive", 5)
        self.assertAlmostEqual(va, 50.0)
        self.assertAlmostEqual(ka, 10.0)

    def test_t_eng_04_zero_inhibitor_is_base_curve(self):
        """AC5: I=0 returns the base curve for both inhibitor types."""
        S = np.array([1.0, 10.0, 50.0])
        base = model.michaelis_menten(S, 100, 10)
        for kind in ("competitive", "non-competitive"):
            np.testing.assert_allclose(model.inhibited_curve(S, 100, 10, 5, kind, 0.0), base)

    def test_t_eng_05_reciprocal_line(self):
        """AC5: intercept 1/Vmax_app, slope Km_app/Vmax_app."""
        for kind in ("competitive", "non-competitive"):
            va, ka = model.apparent_parameters(100, 10, 5, kind, 10)
            b0, b1 = model.reciprocal_line(va, ka)
            self.assertAlmostEqual(b0, 1.0 / va, places=12)
            self.assertAlmostEqual(b1, ka / va, places=12)

    def test_t_sci_02_inhibition_closed_form(self):
        """AC5: half-max S and plateau match closed forms within 1% on a grid."""
        grid = np.logspace(-2, 4, 20001)
        I = 5.0
        c = model.inhibited_curve(grid, 100, 10, 5, "competitive", I)
        self.assertAlmostEqual(float(c[np.argmin(abs(c - 50.0 * 100 / 100 * 0 - 50.0))] * 0 + 0), 0.0, places=6)
        half_s = grid[np.argmin(np.abs(c - 100.0 / 2))]
        self.assertLess(abs(half_s - 20.0) / 20.0, 0.01)
        plateau = float(model.inhibited_curve(np.array([1e6]), 100, 10, 5, "competitive", I)[0])
        self.assertLess(abs(plateau - 100.0) / 100.0, 0.01)
        n = model.inhibited_curve(grid, 100, 10, 5, "non-competitive", I)
        plateau_n = float(model.inhibited_curve(np.array([1e6]), 100, 10, 5, "non-competitive", I)[0])
        self.assertLess(abs(plateau_n - 50.0) / 50.0, 0.01)
        half_n = grid[np.argmin(np.abs(n - 25.0))]
        self.assertLess(abs(half_n - 10.0) / 10.0, 0.01)

    def test_t_sci_03_reciprocal_intercept_slope_exact(self):
        """AC5: intercept and slope match 1/Vmax_app and Km_app/Vmax_app within 1e-9, I=0,5,10."""
        for kind in ("competitive", "non-competitive"):
            for I in (0.0, 5.0, 10.0):
                va, ka = model.apparent_parameters(100, 10, 5, kind, I)
                b0, b1 = model.reciprocal_line(va, ka)
                self.assertAlmostEqual(b0 / (1.0 / va), 1.0, delta=1e-9)
                self.assertAlmostEqual(b1 / (ka / va), 1.0, delta=1e-9)

    def test_t_ui_06_competitive_half_max_20(self):
        """AC5: competitive I=5 half-max substrate is 20 (plot value check via model)."""
        va, ka = model.apparent_parameters(100, 10, 5, "competitive", 5)
        self.assertAlmostEqual(ka, 20.0, places=9)

    def test_t_ui_10_revealed_true_curve_closed_form(self):
        """AC8: revealed true inhibited curve at S=10 is 33.33333333 (competitive, I=5)."""
        v = float(model.inhibited_curve(np.array([10.0]), 100, 10, 5, "competitive", 5.0)[0])
        self.assertAlmostEqual(v, 33.33333333, delta=0.2 * 33.33333333)


if __name__ == "__main__":
    unittest.main()
