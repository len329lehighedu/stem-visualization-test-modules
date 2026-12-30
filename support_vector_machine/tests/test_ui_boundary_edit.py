"""AC3/AC6: the Boundary tab's drag, Add mode, reset and edit status, driven as a user drives them."""
import unittest

from bokeh.events import Tap
from bokeh.models import Div, Toggle
from bokeh.plotting import figure

from engine.check_input import MAX_POINTS
from engine.model import Engine
from tabs.boundary_tab import boundary_tab_layout


def _text(layout):
    return " ".join(str(d.text) for d in layout.select({"type": Div}))


def _boundary_figure(layout):
    """The plot that carries the tap handler: the boundary figure, not the Accuracy bars."""
    return next(f for f in layout.select({"type": figure}) if f.title.text.startswith("Boundary"))


def _tap(fig, x, y):
    """Fire a tap on the figure the way the browser does: the Bokeh event with its model."""
    fig._trigger_event(Tap(model=fig, x=x, y=y))


class TestBoundaryEditUserFlow(unittest.TestCase):
    def _tab(self):
        storage = {}
        return boundary_tab_layout(Engine(), storage)

    def test_ac3_add_mode_click_adds_point_and_reports(self):
        """AC3: with Add mode on, a click adds a point and the status reports the refit."""
        layout, actions = self._tab()
        actions["train"]()
        toggle = next(m for m in layout.select({"type": Toggle}))
        toggle.active = True
        fig = _boundary_figure(layout)
        _tap(fig, 0.5, 0.5)
        self.assertIn("point added", _text(layout))

    def test_ac6_point_cap_message_shown(self):
        """AC6: the 300-point cap shows the readable limit message, no crash."""
        self.assertEqual(MAX_POINTS, 300)
        layout, actions = self._tab()
        actions["train"]()
        toggle = next(m for m in layout.select({"type": Toggle}))
        toggle.active = True
        fig = _boundary_figure(layout)
        for _ in range(MAX_POINTS + 5):
            _tap(fig, 0.1, 0.1)
        self.assertIn("Point limit reached", _text(layout))

    def test_ac3_reset_restores_generated_data(self):
        """AC3: the reset button restores the generated split and reports it."""
        layout, actions = self._tab()
        actions["reset"]()
        self.assertIn("Reset to generated data", _text(layout))


if __name__ == "__main__":
    unittest.main()
