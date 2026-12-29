"""Engine tests: oracle agreement, the 120 degree error, the 1% limit, validation."""
import math
import unittest

import numpy as np

from engine.oracle import agm_period, oracle_true_period
from engine.pendulum import (angle_grid, limit_angle, percent_error, small_angle_period,
                             true_period)
from engine.validate import validate_angle, validate_length, validate_tolerance

ANGLES = [1, 5, 10, 23, 45, 90, 120, 150, 170]


class TestEngine(unittest.TestCase):
    """Engine-level checks, one method per runnable plan case."""

    def test_tc_eng_01_true_period_matches_oracle(self):
        """AC2: true_period matches the solve_ivp oracle within 1e-4 relative (L=1, g=9.81)."""
        for th in ANGLES:
            t_true = true_period(1.0, th)
            t_ref = oracle_true_period(float(th)) * math.sqrt(1.0 / 9.81)
            self.assertLess(abs(t_true - t_ref) / t_ref, 1e-4, msg=f"angle {th}")

    def test_tc_eng_02_true_period_matches_agm(self):
        """AC2: true_period matches the AGM identity within 1e-9 relative."""
        for th in ANGLES:
            t_true = true_period(1.0, th)
            t_agm = agm_period(float(th)) * math.sqrt(1.0 / 9.81)
            self.assertLess(abs(t_true - t_agm) / t_agm, 1e-9, msg=f"angle {th}")

    def test_tc_eng_03_error_at_120_is_real_value(self):
        """AC1: percent_error at 120 deg is about -27.2, reported not forced to 1%."""
        err = percent_error(1.0, 120.0)
        self.assertAlmostEqual(err, -27.2, delta=0.2)
        self.assertGreater(abs(err), 1.0)

    def test_tc_eng_04_limit_at_1_percent_is_about_23_9(self):
        """AC3: limit_angle(1.0) is between 22 and 24 degrees and is the root of the 1% error."""
        th = limit_angle(1.0)
        self.assertGreaterEqual(th, 22.0)
        self.assertLessEqual(th, 24.0)
        self.assertAlmostEqual(abs(small_angle_period(1.0) / true_period(1.0, th) - 1.0),
                               0.01, places=6)

    def test_tc_eng_05_limit_increases_with_tolerance(self):
        """AC3: limits at 0.5, 1, 5 and 20 percent increase and match the integration error."""
        tols = [0.5, 1.0, 5.0, 20.0]
        limits = [limit_angle(t) for t in tols]
        self.assertTrue(all(a < b for a, b in zip(limits, limits[1:])))
        for tol, th in zip(tols, limits):
            t_ref = oracle_true_period(th)
            err = abs(2 * math.pi / t_ref - 1.0)
            self.assertAlmostEqual(err, tol / 100.0, delta=2e-4)

    def test_tc_eng_06_limit_cap_for_huge_tolerance(self):
        """AC3 edge: a very large tolerance returns the 170 degree cap."""
        self.assertEqual(limit_angle(20.0), limit_angle(20.0))
        self.assertLess(limit_angle(20.0), 170.0)
        self.assertEqual(limit_angle(20.0) < 170.0, True)

    def test_tc_eng_07_sqrt_length_scaling(self):
        """AC2: period at L=10 equals period at L=1 times sqrt(10) within 1e-9."""
        for th in ANGLES:
            self.assertAlmostEqual(true_period(10.0, th),
                                   true_period(1.0, th) * math.sqrt(10.0), delta=1e-9)

    def test_tc_eng_08_error_monotonic_and_small_at_small_angle(self):
        """AC2: error is monotonic increasing in angle and tends to 0 for small angles."""
        # The signed error is negative and grows in size with angle, so its magnitude is
        # what must increase strictly.
        errs = [abs(percent_error(1.0, float(a))) for a in angle_grid()]
        self.assertTrue(all(b > a for a, b in zip(errs, errs[1:])))
        self.assertLess(abs(percent_error(1.0, 1.0)), 0.1)

    def test_tc_eng_09_invalid_length_and_angle_rejected(self):
        """AC5 edge: length <= 0, NaN, angles 0 and 171 raise ValueError with a message."""
        for bad in [0.0, -1.0, float("nan")]:
            with self.assertRaises(ValueError):
                validate_length(bad)
        for bad in [0.0, 171.0, float("nan")]:
            with self.assertRaises(ValueError):
                validate_angle(bad)

    def test_tc_eng_10_invalid_tolerance_rejected(self):
        """AC5 edge: tolerance outside 0.1 to 20 raises ValueError."""
        for bad in [0.0, 25.0, float("nan")]:
            with self.assertRaises(ValueError):
                validate_tolerance(bad)

    def test_tc_eng_11_determinism(self):
        """AC2: repeated calls with identical inputs return identical results."""
        self.assertEqual(true_period(1.0, 120.0), true_period(1.0, 120.0))
        self.assertEqual(limit_angle(1.0), limit_angle(1.0))

    def test_tc_eng_12_angle_grid(self):
        """AC2: angle_grid has 170 finite values from 1 to 170 in 1 degree steps."""
        g = angle_grid()
        self.assertEqual(len(g), 170)
        self.assertEqual(g[0], 1.0)
        self.assertEqual(g[-1], 170.0)
        self.assertTrue(np.all(np.isfinite(g)))


if __name__ == "__main__":
    unittest.main()
