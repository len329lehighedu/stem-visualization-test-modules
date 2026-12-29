"""Connection tests: probe alternation and unstable growth reach the UI (plan cases U07, U13)."""

import os
import sys
import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Div

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MODULE_DIR)

from engine.heat_solver import dt_max  # noqa: E402
from engine.model import Engine  # noqa: E402
from tabs.probe_tab import probe_tab_layout  # noqa: E402
from tabs.stability_tab import stability_tab_layout  # noqa: E402


def _all_text(layout):
    """Concatenate the text of every Div in a layout."""
    return " ".join(d.text for d in layout.select({"type": Div}))


class TestConnections(unittest.TestCase):
    def test_probe_alternation_is_computed_and_shown(self):
        """AC2: probe alternation series is non-empty after running, and reaches the plot source."""
        e = Engine()
        storage = {}
        layout, actions = probe_tab_layout(e, storage)
        e.setup(spots=[(0.5, 0.5)])
        e.set_probe(16, 16)
        e.run_steps(50)
        actions["refresh"]()
        sources = list(layout.select({"type": ColumnDataSource}))
        alt = [s for s in sources if "alternation" in s.data]
        self.assertTrue(alt)
        values = alt[0].data["alternation"]
        self.assertGreater(len(values), 1)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in values))
        self.assertEqual(len(values), len(e.probe()["alternation"]))

    def test_unstable_plate_grows_past_bound_in_ui(self):
        """AC2: with dt above the limit, pressing Run shows the growth-bound message after steps."""
        e = Engine()
        storage = {}
        layout, actions = stability_tab_layout(e, storage)
        e.spots = [(0.5, 0.5)]
        e.N = 33
        e.alpha = 1.2e-5
        e.boundary = "insulated"
        limit = dt_max(33, 1.2e-5)
        e.dt = 1.5 * limit
        actions["run_pair"]()
        for _ in range(60):
            actions["run_pair"]()
        self.assertTrue(e.growth_ok(), "unstable growth should exceed 1e6 times the start")
        self.assertIn("too large", _all_text(layout))


if __name__ == "__main__":
    unittest.main()
