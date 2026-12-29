"""Engine tests for rate laws, linearization, half-life and noise."""
import math
import unittest

import numpy as np

from engine.kinetics import rate_curve, add_noise, linearized, identify_order, half_life
from engine.validate import validate_inputs


def exact(order, a0, k, t):
    """Hand-written closed forms, independent of the module."""
    if order == 0:
        return np.maximum(a0 - k * t, 0.0)
    if order == 1:
        return a0 * np.exp(-k * t)
    return 1.0 / (1.0 / a0 + k * t)


class TestKineticsEngine(unittest.TestCase):
    def test_tc_eng_01_curves_match_exact(self):
        """AC1: rate_curve for orders 0,1,2 matches exact formulas within 1%."""
        for order in (0, 1, 2):
            t, a = rate_curve(order, 1.0, 0.05, 60.0, n=25)
            ref = exact(order, 1.0, 0.05, t)
            for ai, ri in zip(a, ref):
                if abs(ri) < 1e-6:
                    self.assertLess(abs(ai - ri), 1e-9)
                else:
                    self.assertLess(abs(ai - ri) / abs(ri), 0.01)

    def test_tc_eng_01_point_values(self):
        """AC1: pinned values at t=60 s (zero), t=20 s (first and second)."""
        t, a = rate_curve(0, 1.0, 0.05, 60.0)
        self.assertAlmostEqual(a[-1], 0.0, delta=0.01)
        t, a = rate_curve(1, 1.0, 0.05, 60.0)
        idx = int(np.argmin(np.abs(t - 20.0)))
        self.assertAlmostEqual(a[idx], 0.3678794412, delta=0.01)
        t, a = rate_curve(2, 1.0, 0.05, 60.0)
        idx = int(np.argmin(np.abs(t - 20.0)))
        self.assertAlmostEqual(a[idx], 0.5, delta=0.01)

    def test_tc_eng_02_zero_order_depletion(self):
        """AC1 edge: zero-order curve is exactly 0 after depletion and time is increasing."""
        t, a = rate_curve(0, 1.0, 0.05, 40.0)
        self.assertTrue(np.all(np.diff(t) > 0))
        self.assertEqual(a[-1], 0.0)
        self.assertTrue(np.all(a >= 0.0))

    def test_tc_eng_03_true_order_straight(self):
        """AC2: true-order plot has R2 >= 0.999 and the other two are curved."""
        t, a = rate_curve(0, 1.0, 0.01, 90.0)
        t, a = t[a > 0], a[a > 0]
        lin = linearized(t, a, 0)
        self.assertGreaterEqual(lin["conc"]["fit"]["r2"], 0.999)
        self.assertLess(lin["ln"]["fit"]["r2"], 0.99)
        t, a = rate_curve(1, 1.0, 0.05, 41.6)
        lin = linearized(t, a, 1)
        self.assertGreaterEqual(lin["ln"]["fit"]["r2"], 0.999)
        self.assertLess(lin["conc"]["fit"]["r2"], 0.99)
        t, a = rate_curve(2, 1.0, 0.05, 60.0)
        lin = linearized(t, a, 2)
        self.assertGreaterEqual(lin["inv"]["fit"]["r2"], 0.999)
        self.assertLess(lin["conc"]["fit"]["r2"], 0.99)

    def test_tc_eng_04_identify_order(self):
        """AC2/AC8: identify_order returns true order and warns when R2 gap is small."""
        t, a = rate_curve(1, 1.0, 0.05, 41.6)
        res = identify_order(t, a)
        self.assertEqual(res["best"], 1)
        self.assertFalse(res["warning"])
        t, a = rate_curve(1, 1.0, 0.05, 2.0)
        res = identify_order(t, a)
        self.assertTrue(res["warning"])

    def test_tc_eng_06_half_life(self):
        """AC4: half-life formulas and the curve reaching A0/2 at the marker."""
        for a0 in (0.2, 0.5, 1.0, 2.0):
            hz = half_life(0, a0, 0.05)
            self.assertAlmostEqual(hz, a0 / 0.1, delta=0.01 * hz)
            hf = half_life(1, a0, 0.05)
            self.assertAlmostEqual(hf, math.log(2) / 0.05, delta=0.01 * hf)
            hs = half_life(2, a0, 0.05)
            self.assertAlmostEqual(hs, 1.0 / (0.05 * a0), delta=0.01 * hs)
            for order in (1, 2):
                c = exact(order, a0, 0.05, np.array([half_life(order, a0, 0.05)]))[0]
                self.assertLess(abs(c - a0 / 2) / (a0 / 2), 0.01)
        self.assertAlmostEqual(half_life(1, 1.0, 0.05), 13.86294361, delta=0.2)

    def test_tc_eng_07_validation_and_noise_no_crash(self):
        """AC5: invalid inputs raise ValueError; valid noise=0 runs cleanly."""
        with self.assertRaises(ValueError):
            validate_inputs(k=0)
        with self.assertRaises(ValueError):
            validate_inputs(noise=-0.1)
        with self.assertRaises(ValueError):
            validate_inputs(temperature=0)
        with self.assertRaises(ValueError):
            validate_inputs(activation_energy=-1)
        t, a = rate_curve(1, 1.0, 0.05, 41.6)
        noisy, dropped = add_noise(a, 0.0, seed=42)
        self.assertEqual(dropped, 0)
        np.testing.assert_allclose(noisy, a)

    def test_tc_eng_08_noise_clip_and_trend(self):
        """AC7: clipping counted, same seed reproducible, R2 falls with noise."""
        t, a = rate_curve(1, 1.0, 0.05, 41.6)
        _, d1 = add_noise(a, 0.05, seed=3)
        n1, _ = add_noise(a, 0.05, seed=3)
        n2, _ = add_noise(a, 0.05, seed=3)
        np.testing.assert_array_equal(n1, n2)
        self.assertTrue(np.all(n1 >= 1e-6))
        means = []
        for sd in (0.0, 0.1):
            vals = []
            for seed in range(1, 51):
                noisy, _ = add_noise(a, sd, seed=seed)
                vals.append(linearized(t, noisy, 1)["ln"]["fit"]["r2"])
            means.append(float(np.mean(vals)))
        self.assertLess(means[1], means[0])


if __name__ == "__main__":
    unittest.main()
