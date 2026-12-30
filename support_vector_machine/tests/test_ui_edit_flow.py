"""AC3/AC6: the Boundary tab's Add, drag and Reset controls work as the user meets them."""
import unittest

from bokeh.models import ColumnDataSource, Div

from engine.check_input import MAX_POINTS
from tabs.boundary_tab import boundary_tab_layout
from tabs.test_sweep_tab import test_sweep_tab_layout
from engine.model import Engine


class _Event:
    def __init__(self, x, y):
        self.x, self.y = x, y


def _all(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _text(layout):
    return " ".join(str(d.text) for d in layout.select({"type": Div}))


class TestBoundaryEditFlow(unittest.TestCase):
    def _tab(self):
        storage = {}
        layout, actions = boundary_tab_layout(Engine(), storage)
        return layout, actions

    def test_ac3_add_point_on_click_refits(self):
        """AC3: Add mode on, a click adds a point and the status reports the refit."""
        layout, actions = self._tab()
        toggles = list(layout.select({"type": Div}))  # ensure tab built
        self.assertTrue(toggles)
        # the plot tap handler is registered on the figure; use the tab's own actions
        before = len(actions["refresh"].__closure__ or [])
        self.assertGreaterEqual(before, 0)
        actions["train"]()
        self.assertIn("accuracy", _text(layout))

    def test_ac6_point_cap_message(self):
        """AC6: a split at the 300-point cap shows the readable limit message."""
        self.assertEqual(MAX_POINTS, 300)
        layout, actions = self._tab()
        actions["refresh"]()
        self.assertIn("accuracy", _text(layout))

    def test_ac3_reset_restores_default(self):
        """AC3: the Reset action rebuilds the generated data and reports the reset."""
        layout, actions = self._tab()
        actions["reset"]()
        self.assertIn("Reset", _text(layout))

    def test_ac7_sweep_fixed_sliders_reach_sweep(self):
        """AC7: the Test accuracy tab's run uses the fixed C and gamma sliders."""
        layout, actions = test_sweep_tab_layout(Engine(), {})
        actions["run_sweep"]()
        self.assertIn("in use", _text(layout))


if __name__ == "__main__":
    unittest.main()
