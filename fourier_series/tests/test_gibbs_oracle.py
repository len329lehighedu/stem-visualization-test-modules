"""Gibbs overshoot checks against an independent reference from scipy.special.sici."""
import unittest

import numpy as np
from scipy.special import sici

from engine import fourier_series as fs


class TestGibbsOracle(unittest.TestCase):
    """AC3, AC5: overshoot fraction, peak position and width."""

    def test_tc_eng_07_max_overshoot_structure(self):
        """AC3,AC5: structure of max_overshoot for square and sawtooth; triangular gives 0."""
        for wave in ("square", "sawtooth"):
            r = fs.max_overshoot(wave, 50)
            self.assertTrue(np.isfinite(r["fraction"]))
            self.assertTrue(np.isfinite(r["peak_position"]))
        self.assertEqual(fs.max_overshoot("triangular", 50)["fraction"], 0.0)

    def test_overshoot_reference_band(self):
        """AC3: square overshoot between 0.085 and 0.094 of the jump for N in 20..1000."""
        si_pi, _ = sici(np.pi)
        reference = si_pi / np.pi - 0.5
        self.assertAlmostEqual(reference, 0.08949, places=4)
        for n in (20, 50, 100, 200, 500, 1000):
            frac = fs.max_overshoot("square", n, zoom_grid_step_max=1.0 / (20 * n))["fraction"]
            self.assertGreaterEqual(frac, 0.085)
            self.assertLessEqual(frac, 0.094)

    def test_peak_position_and_width(self):
        """AC5: peak within 15% of pi/N; width times N within 20% of pi."""
        for n in (50, 200, 1000):
            r = fs.max_overshoot("square", n, zoom_grid_step_max=1.0 / (20 * n))
            self.assertLess(abs(r["peak_position"] - np.pi / n), 0.15 * np.pi / n)
            self.assertLess(abs(r["peak_width"] * n - np.pi), 0.2 * np.pi)

    def test_overshoot_table_monotone_width(self):
        """AC5: peak width decreases monotonically with N; width*N within 20% of pi."""
        table = fs.overshoot_table("square")
        widths = table["peak_width"]
        self.assertTrue(all(widths[i] > widths[i + 1] for i in range(len(widths) - 1)))
        for n, w in zip(table["n"][-5:], widths[-5:]):
            self.assertLess(abs(w * n - np.pi), 0.2 * np.pi)


if __name__ == "__main__":
    unittest.main()
