"""AC5 via the user path: a tap on the boundary plot queries that point."""
import unittest

from bokeh.models import Div

from engine.model import Engine
from tabs.boundary_tab import boundary_tab_layout


def _all_text(layout):
    """Text of every Div in the layout, joined."""
    return " ".join(m.text for m in layout.select({"type": Div}) if isinstance(m.text, str))


class TestTapQuery(unittest.TestCase):

    def test_tap_on_boundary_shows_neighbours(self):
        """AC5: tapping a point on the boundary plot shows its k neighbours and a vote."""
        engine = Engine()
        storage = {}
        layout, actions = boundary_tab_layout(engine, storage)
        actions["refresh"]()
        actions["tap"](_Event(0.0, 0.0))
        self.assertIn("prediction", _all_text(layout))
        self.assertIn("Query updated.", _all_text(layout))


class _Event:
    """Minimal stand-in for a Bokeh tap event carrying x and y."""

    def __init__(self, x, y):
        self.x = x
        self.y = y


if __name__ == "__main__":
    unittest.main()
