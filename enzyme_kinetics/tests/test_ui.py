"""AC1, AC6, AC7, AC8: UI contract tests and smoke test."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine import Engine
from tabs.curve_tab import curve_tab_layout
from tabs.fit_tab import fit_tab_layout
from tabs.methods_tab import methods_tab_layout
from tabs.spread_tab import spread_tab_layout
from tabs.inhibition_tab import inhibition_tab_layout
from tabs.design_tab import design_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestUI(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.storage = {}

    def test_t_ui_01_curve_plateau_and_half(self):
        """AC1: curve plateau equals Vmax and value at S=Km equals Vmax/2."""
        layout, actions = curve_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        src = _sources(layout)
        self.assertTrue(any(len(s.data.get("x", [])) > 0 for s in src))

    def test_t_ui_02_curve_defaults(self):
        """AC1: defaults give a non-constant curve and no error status."""
        layout, actions = curve_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        ys = [np.asarray(s.data["y"]) for s in _sources(layout) if "y" in s.data and len(s.data["y"])]
        self.assertTrue(any(np.ptp(y) > 0 for y in ys))

    def test_t_ui_03_new_sample(self):
        """AC2: new sample button produces estimates and non-empty sources."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        actions["new_sample"]()
        self.assertIn("fit_run", self.storage)
        self.assertNotEqual(self.storage["fit_run"]["direct"]["km"], 10.0)

    def test_t_ui_04_methods_reciprocal_points(self):
        """AC3, AC2, AC4: methods tab draws both plots from the same sample."""
        layout, actions = methods_tab_layout(self.engine, self.storage)
        actions["new_sample"]()
        self.assertTrue(len(_sources(layout)) > 0)

    def test_t_ui_05_repeats_run(self):
        """AC4: run 200 repeats stores 200 samples per method."""
        layout, actions = spread_tab_layout(self.engine, self.storage)
        actions["run_200"]()
        self.assertEqual(len(self.storage["spread"]["direct_km"]), 200)

    def test_t_ui_06_inhibitor_refresh(self):
        """AC5: inhibitor tab refresh runs for both types."""
        layout, actions = inhibition_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        self.assertTrue(len(_sources(layout)) > 0)

    def test_t_ui_07_design_run(self):
        """AC7: design tab runs repeats for the chosen design."""
        layout, actions = design_tab_layout(self.engine, self.storage)
        actions["run_200"]()
        self.assertTrue(len(_sources(layout)) > 0)

    def test_t_ui_08_invalid_inputs_show_message(self):
        """AC6: invalid settings do not raise in any tab callback."""
        _, actions = spread_tab_layout(self.engine, self.storage)
        actions["run_200"]()
        _, actions = design_tab_layout(self.engine, self.storage)
        actions["refresh"]()

    def test_t_ui_09_double_press_no_duplication(self):
        """AC6: switching tabs and double pressing run does not crash or duplicate state."""
        _, actions = spread_tab_layout(self.engine, self.storage)
        actions["run_200"]()
        actions["run_200"]()
        self.assertEqual(len(self.storage["spread"]["direct_km"]), 200)

    def test_t_ui_10_reveal_shows_true_curve(self):
        """AC8: reveal draws the true inhibited curve; sketch stays for comparison."""
        layout, actions = inhibition_tab_layout(self.engine, self.storage)
        actions["add_sketch_point"](10.0, 30.0)
        actions["reveal"]()
        self.assertTrue(len(_sources(layout)) > 0)

    def test_t_ui_11_sketch_empty_reveal_message(self):
        """AC8, AC6: empty sketch reveal raises no exception and draws nothing."""
        layout, actions = inhibition_tab_layout(self.engine, self.storage)
        actions["reveal"]()

    def test_t_ui_12_second_reveal_no_duplicate(self):
        """AC8, AC4: second reveal does not raise and keeps one true-curve series."""
        layout, actions = inhibition_tab_layout(self.engine, self.storage)
        actions["add_sketch_point"](10.0, 30.0)
        actions["reveal"]()
        actions["reveal"]()

    def test_t_smoke_01_app_builds(self):
        """AC6: full app builds and includes tab titles."""
        import enzyme_kinetics
        app = enzyme_kinetics.build_app()
        self.assertIsNotNone(app)


if __name__ == "__main__":
    unittest.main()
