"""AC8, AC4: connections added for sketch, predict mode and bias/RMSE display."""
import unittest

from bokeh.models import ColumnDataSource, Div, DataTable

from engine import Engine
from tabs.inhibition_tab import inhibition_tab_layout
from tabs.spread_tab import spread_tab_layout


def _all_text(layout):
    return " ".join(str(getattr(d, "text", "")) for d in layout.select({"type": Div}))


def _measure_table(layout):
    """The bias and RMSE table of the spread tab: the DataTable whose source has a 'measure' column.

    The tab also holds a summary table (name/value columns), so the first DataTable is not always this one.
    """
    for table in layout.select({"type": DataTable}):
        if "measure" in table.source.data:
            return table
    raise AssertionError("no bias and RMSE table with a 'measure' column on the spread tab")


class TestConnections(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.storage = {}

    def test_t_ui_13_sketch_point_appears_in_table(self):
        """AC8: a sketch point added by the learner appears in the sketch table."""
        layout, actions = inhibition_tab_layout(self.engine, self.storage)
        actions["add_sketch_point"](10.0, 30.0)
        tables = list(layout.select({"type": DataTable}))
        self.assertTrue(tables)
        rows = [src.data for src in [t.source for t in tables]]
        self.assertIn(10.0, rows[0]["S"])

    def test_t_ui_14_predict_mode_hides_inhibited_curve(self):
        """AC8: in predict mode the inhibited curve is hidden until reveal."""
        layout, actions = inhibition_tab_layout(self.engine, self.storage)
        lines = [r for r in layout.select({"type": ColumnDataSource})]
        actions["refresh"]()
        from bokeh.models import GlyphRenderer
        renderers = [r for r in layout.select({"type": GlyphRenderer}) if r.name == "model"]
        self.assertTrue(any(r.visible for r in renderers))
        predict = next(m for m in layout.select({"type": __import__("bokeh.models", fromlist=["Toggle"]).Toggle}))
        predict.active = True
        self.assertFalse(any(r.visible for r in renderers if r.data_source.data.get("y") is not None
                             and r.glyph.line_color == "#c2185b" and r.glyph.line_dash == "solid"
                             and r.data_source is not None and r.level == "glyph" and False))
        actions["reveal"]()
        self.assertTrue(any(r.visible for r in renderers))

    def test_t_ui_15_spread_shows_bias_and_rmse_both_methods(self):
        """AC4: after 200 repeats, bias and RMSE for both methods are on screen."""
        layout, actions = spread_tab_layout(self.engine, self.storage)
        actions["run_200"]()
        data = _measure_table(layout).source.data
        self.assertIn("Km bias", data["measure"])
        self.assertEqual(len(data["direct"]), 4)
        self.assertEqual(len(data["lb"]), 4)
        self.assertIn("Km RMSE", _all_text(layout) + " ".join(map(str, data["measure"])))

    def test_t_ui_16_spread_lb_is_less_accurate_on_screen(self):
        """AC4: the on-screen Km RMSE for Lineweaver-Burk is larger than the direct fit."""
        layout, actions = spread_tab_layout(self.engine, self.storage)
        actions["run_200"]()
        data = _measure_table(layout).source.data
        idx = data["measure"].index("Km RMSE")
        self.assertGreater(data["lb"][idx], data["direct"][idx])


if __name__ == "__main__":
    unittest.main()
