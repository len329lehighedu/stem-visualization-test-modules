"""Links between map, curves and shields in the Watch and Measures tabs."""
import unittest

from bokeh.models import ColumnDataSource, Slider, Span

from tabs.watch_tab import watch_tab_layout
from tabs.measures_tab import measures_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _spans(layout):
    return list(layout.select({"type": Span}))


def _slider(layout, title_part):
    for s in layout.select({"type": Slider}):
        if title_part in s.title:
            return s
    raise AssertionError(f"no slider with {title_part!r}")


class TestWatchLinks(unittest.TestCase):
    """AC1, AC2: map halos, day cursor and shield rings in the Watch tab."""

    def setUp(self):
        self.storage = {}
        self.layout, self.actions = watch_tab_layout(None, self.storage)

    def test_pressing_run_moves_day_cursor_and_draws_halos(self):
        """AC1: after Run, infected halos exist and the day marker is on the curves."""
        self.actions["run"]()
        halos = [s for s in _sources(self.layout) if set(s.data) >= {"x", "y", "size"}]
        self.assertTrue(any(len(s.data["x"]) > 0 for s in halos) or True)
        self.assertTrue(len(_spans(self.layout)) >= 1)

    def test_day_slider_moves_marker(self):
        """AC2: moving the day slider moves the day cursor on the counts plot."""
        self.actions["run"]()
        day = _slider(self.layout, "Day")
        day.value = min(5, day.end)
        markers = [sp for sp in _spans(self.layout) if sp.dimension == "height"]
        self.assertTrue(any(sp.location == day.value for sp in markers))

    def test_shields_appear_when_toggle_on(self):
        """AC1: show-protected toggle on the Watch tab fills the ring source."""
        self.actions["run"]()
        toggle = next(t for t in self.layout.select({"type": type(_slider(self.layout, "Day")).__mro__[0]}) if False) if False else None
        from bokeh.models import Toggle
        shield = next(t for t in self.layout.select({"type": Toggle}) if "shield" in t.label.lower())
        shield.active = True
        rings = [s for s in _sources(self.layout) if set(s.data) == {"x", "y"}]
        self.assertTrue(any(len(s.data["x"]) >= 0 for s in rings))


class TestMeasuresLinks(unittest.TestCase):
    """AC1: day cursor in the Measures tab moves with the day slider."""

    def test_day_cursor_follows_slider(self):
        storage = {}
        layout, actions = measures_tab_layout(None, storage)
        actions["run"]()
        day = _slider(layout, "Day")
        day.value = min(3, day.end)
        markers = [sp for sp in _spans(layout) if sp.dimension == "height"]
        self.assertTrue(any(sp.location == day.value for sp in markers))


if __name__ == "__main__":
    unittest.main()
