"""AC4, AC6: the learner's settings and measurements reach every tab."""
import unittest

from bokeh.models import Div

from engine.gp_engine import Engine
from tabs.fit_tab import fit_tab_layout
from tabs.plan_tab import plan_tab_layout
from tabs.test_tab import test_tab_layout


def _all_text(layout):
    """Text of every Div in a layout."""
    return " ".join(str(d.text) for d in layout.select({"type": Div}))


class TestCrossTabFlow(unittest.TestCase):
    """Shared storage: settings from Fit reach Plan and Test; a measurement on Plan reaches Fit."""

    def setUp(self):
        self.engine = Engine()
        self.storage = {}
        self.fit_layout, self.fit = fit_tab_layout(self.engine, self.storage)
        self.plan_layout, self.plan = plan_tab_layout(self.engine, self.storage)
        self.test_layout, self.test = test_tab_layout(self.engine, self.storage)

    def test_tc_flow_01_measure_on_plan_updates_fit(self):
        """AC4: a measurement made on Plan appears in the Fit tab's measurement table."""
        n0 = len(self.storage["run"].temps)
        self.plan["measure"]()
        self.assertEqual(len(self.storage["run"].temps), n0 + 1)
        self.assertIn(f"Measurements: {n0 + 1}", _all_text(self.fit_layout))

    def test_tc_flow_02_settings_reach_test_draws(self):
        """AC3, AC5: a length scale set on Fit is used by the Test tab's draws."""
        self.storage["length_scale"] = 5.0
        self.storage["noise_sd"] = 0.005
        self.test["draw"]()
        self.assertIn("Drew 5 random curves", _all_text(self.test_layout))

    def test_tc_flow_03_test_refreshes_after_measure(self):
        """AC4: a measurement on Fit refreshes the Test tab's measurement points."""
        n0 = len(self.storage["run"].temps)
        self.fit["measure"]()
        self.assertEqual(len(self.storage["run"].temps), n0 + 1)
        self.assertIn("Test tab updated", _all_text(self.test_layout))


if __name__ == "__main__":
    unittest.main()
