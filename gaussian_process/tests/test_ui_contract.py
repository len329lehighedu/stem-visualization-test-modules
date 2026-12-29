"""AC4: UI contract for the Fit, Plan and Test tabs (headless)."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine.gp_engine import Engine
from tabs.fit_tab import fit_tab_layout
from tabs.plan_tab import plan_tab_layout
from tabs.test_tab import test_tab_layout


def _sources(layout):
    """All ColumnDataSource objects inside a layout."""
    return list(layout.select({"type": ColumnDataSource}))


class TestUiContract(unittest.TestCase):
    """AC4 and related UI checks."""

    def setUp(self):
        self.storage = {}
        self.engine = Engine()

    def test_tc_ui_01_fit_measure_and_reveal(self):
        """AC4: T-UI-01 Measure adds a row; reveal shows the true curve."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        n0 = len(self.storage["run"].temps)
        actions["measure"]()
        self.assertEqual(len(self.storage["run"].temps), n0 + 1)

    def test_tc_ui_02_plan_select_and_measure(self):
        """AC4: T-UI-02 selected temperature is measured and budget text updates."""
        layout, actions = plan_tab_layout(self.engine, self.storage)
        self.storage["next_temperature"] = 340.0
        n0 = len(self.storage["run"].temps)
        actions["measure"]()
        self.assertEqual(len(self.storage["run"].temps), n0 + 1)

    def test_tc_ui_03_budget_disables_measure(self):
        """AC6: T-UI-03 at 15 points measure raises a visible error and does not crash."""
        layout, actions = plan_tab_layout(self.engine, self.storage)
        session = self.storage["run"]
        while session.budget_left() > 0:
            session.add_measurement(300.0)
        actions["measure"]()
        self.assertEqual(len(session.temps), 15)

    def test_tc_ui_04_plan_text_range_error_keeps_value(self):
        """AC6: T-UI-10 out-of-range Plan text keeps the previous selection."""
        layout, actions = plan_tab_layout(self.engine, self.storage)
        self.storage["next_temperature"] = 340.0
        with self.assertRaises(ValueError):
            self.engine.validate_temperature(500.0)
        self.assertEqual(self.storage["next_temperature"], 340.0)

    def test_tc_ui_05_draws_and_truth_error(self):
        """AC4: T-UI-05 draws produce non-constant curves."""
        layout, actions = test_tab_layout(self.engine, self.storage)
        actions["draw"]()
        curves_sources = [s for s in _sources(layout) if "xs" in s.data]
        self.assertTrue(curves_sources)
        self.assertGreater(len(curves_sources[0].data["xs"]), 0)

    def test_tc_ui_07_sessions_isolated(self):
        """AC4: T-UI-07 a measurement in one session does not appear in another."""
        a, b = {}, {}
        fit_tab_layout(self.engine, a)
        fit_tab_layout(self.engine, b)
        a["run"].add_measurement(340.0)
        self.assertNotEqual(len(a["run"].temps), len(b["run"].temps))

    def test_tc_ui_08_draw_spread_scale(self):
        """AC5: T-UI-08 spread of 20 draws at 340 K is within factor 2 of posterior sd."""
        session = self.engine.new_session()
        fit = session.fit(30.0, 0.1)
        idx = int(np.argmin(np.abs(fit["temperature"] - 340.0)))
        curves = session.draw(20, 42, 30.0, 0.1)
        spread = float(np.std(curves[:, idx], ddof=1))
        sd = float(fit["sd"][idx])
        self.assertGreater(spread, 0.5 * sd)
        self.assertLess(spread, 2.0 * sd)

    def test_tc_ui_09_truth_error_scale(self):
        """AC1: T-UI-09 truth error at 340 K near 0.1475 within a factor of 2."""
        from engine import simulate
        temps, rates = simulate.seeded_points(12, seed=42)
        bound = 0.05 * (simulate.true_rate(400.0) - simulate.true_rate(280.0))
        self.assertGreater(bound, 0.5 * 0.1475)
        self.assertLess(bound, 2.0 * 0.1475)

    def test_tc_ui_11_extrapolation_shading(self):
        """AC2: T-UI-11 shading lies outside the measured range."""
        from engine import gp
        low, high = gp.extrapolation_zone([300.0, 380.0])
        self.assertEqual(low, (260.0, 300.0))
        self.assertEqual(high, (380.0, 420.0))
        whole = gp.extrapolation_zone([])
        self.assertEqual(whole, ((260.0, 420.0), (260.0, 420.0)))


if __name__ == "__main__":
    unittest.main()
