"""Coefficient checks against closed forms written independently in this test."""
import unittest

import numpy as np

from engine import fourier_series as fs


class TestCoefficients(unittest.TestCase):
    """AC2, AC7: closed-form coefficients and spectral decay."""

    def test_tc_eng_01_coef_square_closed_form(self):
        """AC2,AC7: square coefficients match 4/(pi n) for odd n and 0 for even n."""
        n = np.arange(1, 1001)
        expected = np.where(n % 2 == 1, 4.0 / (np.pi * n), 0.0)
        got = fs.coefficients("square", 1000)
        mask = expected != 0
        self.assertTrue(np.all(np.abs(got[mask] - expected[mask]) / np.abs(expected[mask]) <= 1e-12))
        self.assertTrue(np.all(got[~mask] == 0.0))

    def test_tc_eng_02_coef_sawtooth_closed_form(self):
        """AC7: sawtooth coefficients match 2(-1)^(n+1)/(pi n)."""
        n = np.arange(1, 1001, dtype=float)
        expected = 2.0 * (-1.0) ** (n + 1) / (np.pi * n)
        got = fs.coefficients("sawtooth", 1000)
        self.assertTrue(np.all(np.abs(got - expected) / np.abs(expected) <= 1e-12))

    def test_tc_eng_03_coef_triangular_closed_form(self):
        """AC7: triangular coefficients match 8(-1)^((n-1)/2)/(pi^2 n^2) for odd n, 0 for even n."""
        n = np.arange(1, 1001)
        odd = n % 2 == 1
        expected = np.where(odd, 8.0 * (-1.0) ** ((n - 1) / 2) / (np.pi ** 2 * n.astype(float) ** 2), 0.0)
        got = fs.coefficients("triangular", 1000)
        mask = odd
        self.assertTrue(np.all(np.abs(got[mask] - expected[mask]) / np.abs(expected[mask]) <= 1e-12))
        self.assertTrue(np.all(got[~mask] == 0.0))

    def test_spectral_slopes(self):
        """AC7: log-log slope -1 for square and sawtooth, -2 for triangular (odd n up to 999)."""
        n = np.arange(1, 1000, 2, dtype=float)
        for wave, target in (("square", -1.0), ("sawtooth", -1.0), ("triangular", -2.0)):
            amp = np.abs(fs.coefficients(wave, 999))[::2]
            slope = np.polyfit(np.log(n), np.log(amp), 1)[0]
            self.assertAlmostEqual(slope, target, delta=0.02)

    def test_tc_eng_11_even_zero_harmonics_no_crash(self):
        """AC1,AC4: even harmonics of square and triangular are exactly zero, no NaN."""
        for wave in ("square", "triangular"):
            b = fs.coefficients(wave, 10)
            self.assertEqual(b[1], 0.0)
            self.assertTrue(np.all(np.isfinite(b)))
            x = np.linspace(-np.pi, np.pi, 200)
            self.assertTrue(np.all(np.isfinite(fs.partial_sum(wave, 10, x))))

    def test_tc_eng_06_target_values(self):
        """AC1: target values for each wave; jump midpoints are 0."""
        self.assertAlmostEqual(float(fs.target("square", np.pi / 2)), 1.0)
        self.assertAlmostEqual(float(fs.target("square", -np.pi / 2)), -1.0)
        self.assertAlmostEqual(float(fs.target("triangular", np.pi / 2)), 1.0)
        self.assertAlmostEqual(float(fs.target("sawtooth", np.pi)), 0.0)
        self.assertAlmostEqual(float(fs.target("square", np.pi)), 0.0, places=9)

    def test_tc_eng_05_partial_sum_deterministic(self):
        """AC2: identical inputs give identical outputs."""
        x = np.linspace(-np.pi, np.pi, 500)
        a = fs.partial_sum("square", 50, x)
        b = fs.partial_sum("square", 50, x)
        self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
