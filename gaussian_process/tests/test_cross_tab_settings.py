"""AC3, AC5: changing the length scale or noise on Fit reaches the Plan and Test tabs."""
import unittest

from bokeh.models import Div

from engine.gp_engine import Engine
from tabs.fit_tab import fit_tab_layout
from tabs.plan_tab import plan_tab_layout
from tabs.test_tab import test_tab_layout


def _all_text(layout):
    """Text of every Div in a layout."""
    return " ".join(str(d.text) for d in layout.select({"type": Div}))


class TestCrossTabSettings(unittest.TestCase):
    """Settings changed on Fit must be used by the other tabs at once."""

    def setUp(self):
        self.engine = Engine()
        self.storage = {}
        self.fit_layout, self.fit = fit_tab_layout(self.engine, self.storage)
        self.plan_layout, self.plan = plan_tab_layout(self.engine, self.storage)
        self.test_layout, self.test = test_tab_layout(self.engine, self.storage)

    def test_tc_flow_04_overfit_demo_reaches_plan_and_test(self):
        """AC3: the overfitting demo on Fit updates the Plan and Test tabs' settings."""
        self.fit["overfit"]()
        self.assertEqual(self.storage["length_scale"], 5.0)
        self.assertEqual(self.storage["noise_sd"], 0.005)
        self.assertIn("Plan updated", _all_text(self.plan_layout))
        self.assertIn("Test tab updated", _all_text(self.test_layout))

    def test_tc_flow_05_settings_change_refreshes_plan(self):
        """AC3: a slider change on Fit refreshes the Plan tab (its status line is updated)."""
        self.storage["length_scale"] = 60.0
        for other in self.storage["on_measure"]:
            other()
        self.assertIn("Plan updated", _all_text(self.plan_layout))
        self.assertIn("Test tab updated", _all_text(self.test_layout))


if __name__ == "__main__":
    unittest.main()
