"""AC6: invalid input, edge sizes, budget and tab construction."""
import unittest

import numpy as np

from engine import checks, gp, simulate
from engine.run import Session, OVERFIT_PRESET


class TestChecks(unittest.TestCase):
    """AC6 validation and edge sizes."""

    def test_tc_eng_08_settings_validation(self):
        """AC6: T-ENG-08 invalid settings raise; boundaries and preset accepted."""
        for bad in [(0.0, 0.1), (-3.0, 0.1), (4.9, 0.1), (151.0, 0.1), (30.0, -0.1),
                    (30.0, 0.001), (30.0, 0.6), (float("nan"), 0.1), (30.0, float("inf"))]:
            with self.assertRaises(ValueError):
                checks.validate_settings(*bad)
        checks.validate_settings(5.0, 0.005)
        checks.validate_settings(150.0, 0.5)
        checks.validate_settings(*OVERFIT_PRESET)

    def test_tc_eng_09_temperature_validation(self):
        """AC6: T-ENG-09 temperature outside 280-400 or NaN raises; boundaries accepted."""
        for bad in [279.9, 400.1, 500.0, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                checks.validate_temperature(bad)
        self.assertEqual(checks.validate_temperature(280.0), 280.0)
        self.assertEqual(checks.validate_temperature(400.0), 400.0)

    def test_tc_eng_10_budget_and_duplicates(self):
        """AC6: T-ENG-10 15 measurements max; duplicates allowed."""
        s = Session()
        s.add_measurement(340.0)
        s.add_measurement(340.0)
        while s.budget_left() > 0:
            s.add_measurement(300.0)
        with self.assertRaises(ValueError):
            s.add_measurement(340.0)
        self.assertEqual(len(s.temps), 15)

    def test_tc_eng_11_edge_sizes(self):
        """AC6: T-ENG-11 single point, duplicates, length 150 give finite output."""
        u, y, _, _ = gp.standardise([340.0], [0.5])
        mean, sd, cov = gp.posterior(u, y, gp.grid_u(), 150.0, 0.1)
        self.assertTrue(np.all(np.isfinite(mean)) and np.all(np.isfinite(sd)))
        u, y, _, _ = gp.standardise([340.0, 340.0], [0.5, 0.52])
        mean, sd, _ = gp.posterior(u, y, gp.grid_u(), 30.0, 0.1)
        self.assertTrue(np.all(np.isfinite(mean)) and np.all(np.isfinite(sd)))

    def test_tc_eng_12_simulator(self):
        """AC1: T-ENG-12 truth spans about 0.05 to 3, monotone; seeded measure reproducible."""
        grid = np.linspace(280.0, 400.0, 200)
        r = simulate.true_rate(grid)
        self.assertAlmostEqual(float(r[0]), 0.05, places=2)
        self.assertAlmostEqual(float(r[-1]), 3.0, places=2)
        self.assertTrue(np.all(np.diff(r) > 0))
        self.assertEqual(simulate.measure(340.0, 0), simulate.measure(340.0, 0))

    def test_tc_sci_05_sanity(self):
        """AC6: T-SCI-05 same seed identical; empty data is the prior."""
        mean, sd, _ = gp.posterior(np.array([]), np.array([]), gp.grid_u(), 30.0, 0.1)
        self.assertTrue(np.allclose(mean, 0.0))
        self.assertTrue(np.allclose(sd, 1.0))


class TestSmokeAndTabs(unittest.TestCase):
    """AC6: the entry builds, every tab builds and each action runs."""

    def test_tc_smk_01_app_builds(self):
        """AC6: T-SMK-01 build_app returns a layout with the three tab titles."""
        import Rate_GP
        from bokeh.models import Tabs
        app = Rate_GP.build_app()
        tab_widgets = list(app.select({"type": Tabs}))
        self.assertTrue(tab_widgets, "build_app must contain a Tabs widget")
        titles = [t.title for t in tab_widgets[0].tabs]
        for title in ("Fit", "Plan", "Test"):
            self.assertIn(title, titles)

    def test_tc_ui_04_invalid_settings_message(self):
        """AC6: T-UI-04 invalid length or noise gives an error, previous fit unchanged."""
        s = Session()
        good = s.fit(30.0, 0.1)["mean"].copy()
        with self.assertRaises(ValueError):
            s.fit(0.0, 0.1)
        with self.assertRaises(ValueError):
            s.fit(30.0, -0.1)
        self.assertTrue(np.allclose(s.fit(30.0, 0.1)["mean"], good))


if __name__ == "__main__":
    unittest.main()
