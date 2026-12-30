"""AC3/AC7: Add mode can add a class -1 point, and only support vectors are ringed."""
import unittest

from bokeh.document import Document
from bokeh.models import CDSView, Div, Select, Toggle
from bokeh.plotting import figure

from engine.model import Engine
from tabs.boundary_tab import boundary_tab_layout


def _all_models(layout):
    return list(layout.select({}))


class _Event:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class TestAddLabel(unittest.TestCase):
    """AC3: a -1 point added through the UI is stored with label -1."""

    def setUp(self):
        self.storage = {}
        self.layout, self.actions = boundary_tab_layout(Engine(), self.storage)
        self.doc = Document()
        self.doc.add_root(self.layout)

    def _find(self, cls, title=None):
        for m in _all_models(self.layout):
            if isinstance(m, cls) and (title is None or getattr(m, "title", None) == title):
                return m
        raise AssertionError(f"no {cls.__name__} titled {title}")

    def _status_text(self):
        return " ".join(m.text for m in _all_models(self.layout) if isinstance(m, Div))

    def test_add_negative_point(self):
        """AC3: choose -1, turn on Add mode, click; the new point carries label -1."""
        add_label = self._find(Select, "Label for added points")
        add_label.value = "-1"
        add_mode = self._find(Toggle)
        add_mode.active = True
        # Pick the figure that has the tap handler: select() order is not fixed, and the
        # accuracy bar chart is a figure too.
        fig = next(m for m in _all_models(self.layout)
                   if isinstance(m, figure) and m._event_callbacks.get("tap"))
        # Fire the tap handler registered on the figure.
        for cb in fig._event_callbacks.get("tap", []):
            cb(_Event(0.5, 0.5))
        # The tab's own state is not exposed; the status text reports the label used.
        self.assertIn("label -1", self._status_text())
        self.assertIn("point added", self._status_text())

    def test_only_support_vectors_are_ringed(self):
        """AC1: the support-vector ring uses a CDSView filter on the sv flag."""
        from bokeh.models import BooleanFilter
        # Bokeh gives every glyph renderer its own AllIndices view, and select() order is not
        # fixed, so pick the view that carries the support-vector BooleanFilter.
        views = [m for m in _all_models(self.layout)
                 if isinstance(m, CDSView) and isinstance(m.filter, BooleanFilter)]
        self.assertTrue(views, "no CDSView found for the support-vector ring")
        self.assertIsInstance(views[0].filter, BooleanFilter)
        self.actions["train"]()
        flags = list(views[0].filter.booleans)
        self.assertTrue(any(flags) and not all(flags))


if __name__ == "__main__":
    unittest.main()
