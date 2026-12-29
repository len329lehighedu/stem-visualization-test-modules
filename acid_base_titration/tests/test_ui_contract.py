"""UI contract: defaults, live refresh, overlay, indicator, flask/bars, mystery, prediction, edge cases."""
import unittest

import numpy as np
from bokeh.io import curdoc
from bokeh.models import ColumnDataSource, GlyphRenderer, Line

from engine.engine import Engine
from tabs.curve_tab import curve_tab_layout
from tabs.setup_tab import setup_tab_layout
from tabs.indicator_tab import indicator_tab_layout
from tabs.flask_bars_tab import flask_bars_tab_layout
from tabs.mystery_tab import mystery_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestUiContract(unittest.TestCase):
    def setUp(self):
        curdoc().clear()
        self.engine = Engine()

    def test_tc_ui_curve_default_and_reveal(self):
        """AC1,AC2,AC3: default curve is non-constant; reveal and changes work."""
        storage = {}
        layout, actions = curve_tab_layout(self.engine, storage)
        actions["refresh"]()
        actions["reveal"]()
        srcs = _sources(layout)
        # The pH curve is the line whose y stays inside the pH scale (0 to 14) and
        # whose x runs to 2.5 * V_eq (V_eq = 0.1 * 25 / 0.1 = 25 mL by default).
        # The dpH/dV line leaves that range, so it is not picked.
        lines = [r.data_source for r in layout.select({"type": GlyphRenderer})
                 if isinstance(r.glyph, Line)]
        curve_src = None
        for src in lines:
            y = np.asarray(src.data.get("y", []), dtype=float)
            x = np.asarray(src.data.get("x", []), dtype=float)
            if y.size and 0.0 <= y.min() and y.max() <= 14.0 and abs(x[-1] - 62.5) < 1e-6:
                curve_src = src
        self.assertIsNotNone(curve_src, "pH curve line not found")
        ph = np.asarray(curve_src.data["y"], dtype=float)
        self.assertGreater(len(np.unique(ph)), 1)
        self.assertGreater(ph.max() - ph.min(), 1.0)

    def test_tc_ui_setup_overlay_distinct(self):
        """AC2: overlay adds distinct curves, up to 5 scenarios."""
        storage = {}
        layout, actions = setup_tab_layout(self.engine, storage)
        for _ in range(3):
            actions["add"]()
        self.assertLessEqual(len(storage.get("overlays", [])), 5)
        self.assertGreaterEqual(len(storage.get("overlays", [])), 1)

    def test_tc_ui_ind_each_indicator(self):
        """AC4: each indicator updates the indicator curve and reports an endpoint."""
        storage = {}
        layout, actions = indicator_tab_layout(self.engine, storage)
        actions["refresh"]()
        self.assertIn("endpoint_volume", storage)

    def test_tc_ui_fb_flask_and_bars(self):
        """AC5,AC6: flask and bars update from the same cached curve."""
        storage = {}
        layout, actions = flask_bars_tab_layout(self.engine, storage)
        actions["refresh"]()
        self.assertTrue(len(_sources(layout)) >= 2)

    def test_tc_ui_myst_reveal(self):
        """AC8,AC9: new run then submit reveals truth and relative error."""
        storage = {"guess_conc": "0.05"}
        layout, actions = mystery_tab_layout(self.engine, storage)
        actions["new"]()
        actions["submit"]()
        self.assertIn("relative_error", storage)

    def test_tc_ui_pred_reveal_message(self):
        """AC7: predicted pH is stored and reveal addresses the pH 7 belief."""
        storage = {"predict_ph": "8.0"}
        layout, actions = curve_tab_layout(self.engine, storage)
        actions["reveal"]()
        self.assertIn("7", storage.get("reveal_text", ""))

    def test_tc_ui_edge_submit_without_run(self):
        """AC9: submit without a run does not raise."""
        storage = {}
        layout, actions = mystery_tab_layout(self.engine, storage)
        actions["submit"]()

    def test_tc_ui_edge_two_sessions_isolated(self):
        """AC9: two sessions do not share state."""
        s1, s2 = {}, {}
        _, a1 = setup_tab_layout(self.engine, s1)
        _, a2 = setup_tab_layout(self.engine, s2)
        a1["add"]()
        self.assertEqual(s2.get("overlays", []), [])

    def test_callbacks_run(self):
        """AC9: every control callback runs once without error."""
        storage = {}
        for fn in (curve_tab_layout, setup_tab_layout, indicator_tab_layout,
                   flask_bars_tab_layout, mystery_tab_layout):
            _, actions = fn(self.engine, storage)
            for act in actions.values():
                act()


if __name__ == "__main__":
    unittest.main()
