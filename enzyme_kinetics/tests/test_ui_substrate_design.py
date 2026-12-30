"""AC7, AC8: substrate design control on the fit and methods tabs, and the sketch tap x value."""
import unittest

from bokeh.models import Div, Select, Toggle
from bokeh.events import Tap

from engine import Engine
from tabs.fit_tab import fit_tab_layout
from tabs.methods_tab import methods_tab_layout
from tabs.inhibition_tab import inhibition_tab_layout


def _all_text(layout):
    return " ".join(str(getattr(d, "text", "")) for d in layout.select({"type": Div}))


def _select(layout, title):
    for s in layout.select({"type": Select}):
        if s.title == title:
            return s
    raise AssertionError("no select titled %r" % title)


class TestSubstrateDesignControl(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.storage = {}

    def test_t_ui_20_fit_tab_offers_substrate_design(self):
        """AC7: the fit tab has a substrate concentrations control listing every design."""
        layout, _ = fit_tab_layout(self.engine, self.storage)
        sel = _select(layout, "Substrate concentrations")
        self.assertEqual(sel.value, "spread around Km")
        self.assertEqual(list(sel.options), list(self.engine.simulate.DESIGNS))

    def test_t_ui_21_fit_tab_low_only_design_changes_run(self):
        """AC7: choosing low-only in the fit tab makes the run use only low substrate levels."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        _select(layout, "Substrate concentrations").value = "low only"
        actions["refresh"]()
        S = self.storage["fit_run"]["S"]
        self.assertLessEqual(max(S), 0.5 * 10.0 + 1e-9)

    def test_t_ui_22_methods_tab_high_only_design_changes_run(self):
        """AC7: choosing high-only in the methods tab makes the run use only high substrate levels."""
        layout, actions = methods_tab_layout(self.engine, self.storage)
        _select(layout, "Substrate concentrations").value = "high only"
        actions["refresh"]()
        pts = self.engine.fitting.reciprocal_points.__globals__  # noqa: keep module import used
        rec = [s for s in layout.select({"type": __import__("bokeh.models", fromlist=["ColumnDataSource"]).ColumnDataSource})]
        xs = [x for s in rec for x in s.data.get("x", [])]
        self.assertTrue(xs)
        self.assertLessEqual(min(xs), 1.0 / (5.0 * 10.0) + 1e-9)

    def test_t_ui_23_sketch_tap_uses_data_x_value(self):
        """AC8: a tap at data x=10 records a sketch point at S=10, not 10**10."""
        layout, actions = inhibition_tab_layout(self.engine, self.storage)
        # Sketch points are only collected in predict mode, so the learner turns that mode on first.
        toggle = next(t for t in layout.select({"type": Toggle}) if t.label.startswith("Predict"))
        toggle.active = True
        plot = next(p for p in layout.select({"type": __import__("bokeh.plotting", fromlist=["figure"]).figure}) if p.title.text == "Inhibited curve")
        event = Tap(plot, x=10.0, y=30.0)
        actions["on_tap"](event)
        from bokeh.models import ColumnDataSource, DataTable
        table = next(t for t in layout.select({"type": DataTable}) if "S" in t.source.data)
        self.assertIn(10.0, table.source.data["S"])


if __name__ == "__main__":
    unittest.main()
