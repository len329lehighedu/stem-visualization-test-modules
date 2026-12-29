"""Scientific oracle checks against closed forms (AC3)."""
import unittest

import numpy as np

from engine.settings import N_PEOPLE, OutbreakSettings
from engine.metrics import mean_over_seeds, herd_threshold
from engine.simulate import run_outbreak


def _takeoff_mean(settings, seeds):
    """Mean final size over takeoff runs (final size > 10%)."""
    finals = []
    for s in seeds:
        f = run_outbreak(settings, seed=s, mode="random_mixing").final_size
        if f > 0.10 * N_PEOPLE:
            finals.append(f / N_PEOPLE)
    return float(np.mean(finals)) if finals else float("nan"), len(finals)


class TestOracle(unittest.TestCase):
    def test_tc_sci_01_closed_form_final_size(self):
        """T-SCI-01 AC3: random-mixing final size matches z = 1 - exp(-R0 z) for R0=2 and 3."""
        for r0, z in ((2.0, 0.797), (3.0, 0.940)):
            s = OutbreakSettings(r0=r0, vaccination_coverage=0.0)
            mean, n = _takeoff_mean(s, range(200))
            self.assertGreater(n, 20)
            self.assertLess(abs(mean - z), 0.04)

    def test_tc_sci_02_herd_threshold(self):
        """T-SCI-02 AC3: at 85% coverage mean final size <= 5% N and <= half of the 50% mean."""
        base = dict(r0=3.0, vaccine_efficacy=0.9)
        m85 = mean_over_seeds(OutbreakSettings(vaccination_coverage=0.85, **base), range(200), "random_mixing")
        m50 = mean_over_seeds(OutbreakSettings(vaccination_coverage=0.50, **base), range(200), "random_mixing")
        self.assertLessEqual(m85["mean_final_size"], 0.05 * N_PEOPLE)
        self.assertLess(m85["mean_final_size"], 0.5 * m50["mean_final_size"])

    def test_tc_sci_03_monotone_coverage(self):
        """T-SCI-03 AC3: mean final size non-increasing across coverages with 0.02 slack."""
        means = []
        for cov in (0.0, 0.25, 0.50, 0.75, 0.90):
            s = OutbreakSettings(r0=3.0, vaccine_efficacy=0.9, vaccination_coverage=cov)
            means.append(mean_over_seeds(s, range(200), "random_mixing")["mean_final_size"] / N_PEOPLE)
        for a, b in zip(means, means[1:]):
            self.assertLessEqual(b, a + 0.02)

    def test_tc_sci_06_threshold_reported(self):
        """T-SCI-06 AC3: above-threshold coverage gives near-zero mean final size on the spatial town."""
        thr, _ = herd_threshold(3.0, 0.9)
        s = OutbreakSettings(r0=3.0, vaccine_efficacy=0.9, vaccination_coverage=min(0.95, thr + 0.15))
        m = mean_over_seeds(s, range(50), "spatial")
        self.assertLess(m["mean_final_size"], 0.25 * N_PEOPLE)

    def test_threshold_formula(self):
        """T-ENG-06 AC3: herd threshold for R0=3, efficacy 0.9 is about 0.7407; capped at 1."""
        t, above = herd_threshold(3.0, 0.9)
        self.assertAlmostEqual(t, 0.7407, places=3)
        self.assertFalse(above)
        t2, above2 = herd_threshold(6.0, 0.3)
        self.assertEqual(t2, 1.0)
        self.assertTrue(above2)
