"""F9: the grey extrapolation zones on the Fit and Plan plots lie outside the measured range."""
import unittest

from bokeh.models import ColumnDataSource, Quad

from engine.gp_engine import Engine
from tabs.fit_tab import fit_tab_layout
from tabs.plan_tab import plan_tab_layout


def _grey_quads(layout):
    """Every grey quad in a layout, as (left column, right column, its source)."""
    found = []
    for glyph in layout.select({"type": Quad}):
        if glyph.fill_color == "grey":
            found.append((glyph.left, glyph.right))
    return found


class TestExtrapolationShading(unittest.TestCase):
    """F9: the shaded zones read the low and high parts of the zone source."""

    def setUp(self):
        self.engine = Engine()
        self.storage = {}

    def test_tc_f9_fit_zones_use_zone_columns(self):
        """F9: on Fit, the zones are read from the left and right columns, not swapped."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        session = self.storage["run"]
        low, high = min(session.temps), max(session.temps)
        quads = _grey_quads(layout)
        self.assertEqual(len(quads), 2)
        for left, right in quads:
            self.assertEqual(left, "left")
            self.assertEqual(right, "right")
        zone = layout.select({"type": ColumnDataSource})
        zones = [s for s in zone if set(s.data) == {"left", "right"}]
        self.assertTrue(zones)
        self.assertEqual(zones[0].data["left"], [260.0, high])
        self.assertEqual(zones[0].data["right"], [low, 420.0])

    def test_tc_f9_plan_zones_use_zone_columns(self):
        """F9: on Plan, both plots read the zones from the left and right columns."""
        layout, actions = plan_tab_layout(self.engine, self.storage)
        quads = _grey_quads(layout)
        self.assertEqual(len(quads), 4)
        for left, right in quads:
            self.assertEqual(left, "left")
            self.assertEqual(right, "right")


if __name__ == "__main__":
    unittest.main()
