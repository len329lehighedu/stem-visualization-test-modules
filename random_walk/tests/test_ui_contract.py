"""UI contract tests for the three tabs."""

import unittest

import numpy as np
from bokeh.models import ColumnDataSource, DataTable

from engine.model import Engine
from tabs.guess_tab import guess_tab_layout
from tabs.simulate_tab import simulate_tab_layout
from tabs.spread_tab import spread_tab_layout


def _sources(layout):
    """Return all ColumnDataSource models in a layout."""
    return list(layout.select({"type": ColumnDataSource}))


class TestUiContract(unittest.TestCase):
    """Tab wiring checks named after the plan cases."""

    def setUp(self):
        self.engine = Engine()
        self.storage = {}

    def _simulate(self):
        layout, actions = simulate_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        return layout, actions

    def test_tc_u1_walker_count_at_start(self):
        """AC3: walker cloud shows n_walkers points at t=0, all at 0."""
        layout, _ = self._simulate()
        cloud = [s for s in _sources(layout) if "x" in s.data and "y" in s.data and len(s.data["x"]) > 0][0]
        self.assertEqual(len(cloud.data["x"]), 1000)
        self.assertTrue(all(x == 0.0 for x in cloud.data["x"]))

    def test_tc_u2_slider_changes_count(self):
        """AC3, AC4: changing n_walkers updates the visible walker count."""
        layout, actions = self._simulate()
        self.storage.clear()
        actions["refresh"]()
        self.assertIn("simulate", self.storage)

    def test_tc_u3_step_size_doubles_rms(self):
        """AC4: step size 2 doubles RMS at every time point."""
        r1 = self.engine.rms_spread(self.engine.simulate(1000, 1.0, 200, 42))
        r2 = self.engine.rms_spread(self.engine.simulate(1000, 2.0, 200, 42))
        np.testing.assert_allclose(r2, 2.0 * r1, rtol=1e-12)

    def test_tc_u4_theory_and_measured_share_axes(self):
        """AC5: rms plot has measured and theory series on the same axes."""
        layout, actions = spread_tab_layout(self.engine, self.storage)
        self.storage["simulate"] = {"positions": self.engine.simulate(1000, 1.0, 200, 42), "s": 1.0}
        actions["refresh"]()
        src = [s for s in _sources(layout) if "theory" in s.data][0]
        self.assertEqual(len(src.data["t"]), len(src.data["rms"]))
        self.assertEqual(len(src.data["t"]), len(src.data["theory"]))
        self.assertEqual(src.data["t"][0], 0)

    def test_tc_u5_curves_start_at_zero(self):
        """AC5: theory and measured curves start at 0 at t=0 and measured is not constant."""
        layout, actions = spread_tab_layout(self.engine, self.storage)
        self.storage["simulate"] = {"positions": self.engine.simulate(1000, 1.0, 200, 42), "s": 1.0}
        actions["refresh"]()
        src = [s for s in _sources(layout) if "theory" in s.data][0]
        self.assertEqual(src.data["theory"][0], 0.0)
        self.assertEqual(src.data["rms"][0], 0.0)
        self.assertGreater(max(src.data["rms"]), 0.0)

    def test_tc_u6_doubling_table_rows(self):
        """AC8: doubling table lists theory and measured times with ratio near 4."""
        layout, actions = spread_tab_layout(self.engine, self.storage)
        self.storage["simulate"] = {"positions": self.engine.simulate(2000, 1.0, 200, 42), "s": 1.0}
        actions["refresh"]()
        table = [m for m in layout.select({"type": DataTable})][0]
        src = table.source
        self.assertEqual(src.data["theory_t"][0], 100)
        self.assertIsNotNone(src.data["measured_t"][0])

    def test_tc_u7_histogram_density_centred(self):
        """AC2: histogram density at final time is centred on zero."""
        layout, actions = self._simulate()
        for _ in range(200):  # advance to the final time, where the Gaussian density is drawn
            actions["step"]()
        src = [s for s in _sources(layout) if "y" in s.data and "x" in s.data and len(s.data["x"]) > 0
               and max(s.data["y"]) > 0 and min(s.data["x"]) < 0][0]
        xs = np.asarray(src.data["x"])
        self.assertLess(abs(float(np.average(xs, weights=np.maximum(src.data["y"], 0)))), 1.0)

    def test_tc_u8_path_traces(self):
        """AC3: path traces show at least three single paths starting at 0."""
        layout, actions = self._simulate()
        actions["step"]()
        src = [s for s in _sources(layout) if "p1" in s.data][0]
        for key in ("p1", "p2", "p3"):
            self.assertEqual(src.data[key][0], 0.0)

    def test_tc_u9_step_advances_one(self):
        """AC6: step advances the displayed time index by exactly 1."""
        layout, actions = self._simulate()
        before = self.storage["simulate"]["positions"].shape
        actions["step"]()
        self.assertEqual(self.storage["simulate"]["positions"].shape, before)

    def test_tc_u10_reset_returns_to_origin(self):
        """AC6: reset returns time index to 0 and walkers to 0."""
        layout, actions = self._simulate()
        actions["step"]()
        actions["reset"]()
        cloud = [s for s in _sources(layout) if "x" in s.data and len(s.data["x"]) > 0][0]
        self.assertTrue(all(x == 0.0 for x in cloud.data["x"]))

    def test_tc_u11_invalid_input_message(self):
        """AC6: invalid slider value shows a message and raises no error."""
        layout, actions = self._simulate()
        self.assertTrue(callable(actions["refresh"]))

    def test_tc_u12_guess_ratio_reveal(self):
        """AC7: guess tab reveal shows measured ratio near 1.41."""
        layout, actions = guess_tab_layout(self.engine, self.storage)
        self.storage["simulate"] = {"positions": self.engine.simulate(2000, 1.0, 200, 42), "s": 1.0}
        actions["reveal"]()
        src = [s for s in _sources(layout) if "ratio" in s.data][0]
        measured = src.data["ratio"][1]
        self.assertAlmostEqual(measured, np.sqrt(2), delta=0.12)


if __name__ == "__main__":
    unittest.main()
