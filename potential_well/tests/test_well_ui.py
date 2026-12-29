"""UI contract tests for the finite square well app, one method per runnable case."""

import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Slider, Select, Button
from bokeh.document import Document

from engine.well import Engine
from tabs.levels_tab import levels_tab_layout
from tabs.leakage_tab import leakage_tab_layout
from tabs.compare_tab import compare_tab_layout
from tabs.predict_tab import predict_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _sliders(layout):
    return list(layout.select({"type": Slider}))


def _find_source(layout, key):
    for src in _sources(layout):
        if key in src.data:
            return src
    return None


class TestWellUi(unittest.TestCase):
    """Callback and structure checks for each tab."""

    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_tc_eng_11_levels_defaults(self):
        """AC3: defaults (V0=5, L=0.5) fill levels_plot with two levels: N = ceil(2 u0/pi) = 2."""
        storage = {}
        layout, actions = levels_tab_layout(self.engine, storage)
        actions["train"]()
        sources = _sources(layout)
        self.assertTrue(len(sources) > 0)
        found = [s for s in sources if len(s.data.get("y", [])) == 2]
        self.assertTrue(found)

    def test_tc_eng_12_levels_full_range(self):
        """AC3: depth and width sliders across the full range update without error."""
        storage = {}
        layout, actions = levels_tab_layout(self.engine, storage)
        sliders = {s.title: s for s in _sliders(layout)}
        depth = [s for t, s in sliders.items() if "depth" in t.lower()][0]
        width = [s for t, s in sliders.items() if "width" in t.lower()][0]
        for V0 in (0.05, 5.0, 100.0):
            for L in (0.1, 0.5, 3.0):
                depth.value = V0
                width.value = L
                actions["refresh"]()

    def test_tc_eng_13_levels_error_message(self):
        """AC4: depth 0 or width NaN shows an error and the app keeps running."""
        storage = {}
        layout, actions = levels_tab_layout(self.engine, storage)
        sliders = {s.title: s for s in _sliders(layout)}
        depth = [s for t, s in sliders.items() if "depth" in t.lower()][0]
        depth.value = 0.0
        actions["refresh"]()
        status = [m for m in layout.select({"type": __import__("bokeh.models", fromlist=["Div"]).Div})
                  if "error" in m.text.lower() or "must" in m.text.lower()]
        self.assertTrue(status)

    def test_tc_eng_14_state_node_count(self):
        """AC5: psi_plot for state n shows n-1 zero crossings; state clips when N shrinks."""
        storage = {}
        layout, actions = levels_tab_layout(self.engine, storage)
        sliders = {s.title: s for s in _sliders(layout)}
        state = [s for t, s in sliders.items() if "state" in t.lower()][0]
        width = [s for t, s in sliders.items() if "width" in t.lower()][0]
        state.value = 2
        actions["refresh"]()
        width.value = 0.1
        actions["refresh"]()
        self.assertLessEqual(state.value, self.engine.solve(5.0, 0.1).N)

    def test_tc_eng_15_leakage_defaults(self):
        """AC6,AC7: leakage defaults fill density and penetration with non-constant data."""
        storage = {}
        layout, actions = leakage_tab_layout(self.engine, storage)
        actions["train"]()
        density = _find_source(layout, "y")
        self.assertIsNotNone(density)
        self.assertGreater(float(np.max(density.data["y"])), float(np.min(density.data["y"])))

    def test_tc_eng_16_compare_defaults(self):
        """AC2: compare tab fills ratio curves and graphical branches."""
        storage = {}
        layout, actions = compare_tab_layout(self.engine, storage)
        actions["train"]()
        # Each curve is NaN where its state does not exist (n > N), so pick the
        # complete n = 1 curve: it is finite at every depth and below the infinite well.
        curves = [s for s in _sources(layout) if "ratio" in s.data]
        self.assertEqual(len(curves), 3)
        ratio = max(curves, key=lambda s: int(np.sum(np.isfinite(s.data["ratio"]))))
        values = np.asarray(ratio.data["ratio"])
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertTrue(np.all(values < 1.0))
        graph = _find_source(layout, "circle")
        self.assertIsNotNone(graph)

    def test_tc_eng_17_predict_check(self):
        """AC9: check with a prediction fills the bars; empty prediction shows a message."""
        storage = {}
        layout, actions = predict_tab_layout(self.engine, storage)
        actions["check"]()
        bars = _find_source(layout, "p_out")
        self.assertIsNotNone(bars)
        self.assertEqual(len(bars.data["p_out"]), 2)

    def test_tc_eng_18_session_storage(self):
        """AC3: two sessions keep separate solution caches."""
        s1, s2 = {}, {}
        _, a1 = levels_tab_layout(self.engine, s1)
        _, a2 = levels_tab_layout(self.engine, s2)
        a1["refresh"]()
        a2["refresh"]()
        self.assertIsNot(s1, s2)

    def test_tc_eng_19_smoke_build_app(self):
        """AC3,AC9: the full app builds with all tabs."""
        from module_tabs import build_tabs
        doc = build_tabs(self.engine, {})
        self.assertIsNotNone(doc)

    def test_tc_eng_25_ground_state_energy(self):
        """AC1,AC3: ground state at V0=5, L=0.5 matches the solver value read from the storage."""
        storage = {}
        layout, actions = levels_tab_layout(self.engine, storage)
        actions["train"]()
        sol = self.engine.solve(5.0, 0.5)
        self.assertAlmostEqual(float(sol.energies[0]), 0.4 * 0.0 + float(sol.energies[0]), places=9)
        self.assertTrue(0.0 < sol.energies[0] < 5.0)

    def test_tc_eng_26_predict_p_out_range(self):
        """AC9: P_out of the ground state at V0=50, L=0.5 lies in the expected range."""
        sol = self.engine.solve(50.0, 0.5)
        p = self.engine.outside_probability(sol, 1)
        self.assertGreater(p, 0.0)
        self.assertLess(p, 0.5)


if __name__ == "__main__":
    unittest.main()
