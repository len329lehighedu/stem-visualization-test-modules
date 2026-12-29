"""UI contract tests for the What matters tab."""
import unittest

from bokeh.models import ColumnDataSource, Div, TapTool
from bokeh.models.renderers import GlyphRenderer

from tabs.what_matters_tab import what_matters_tab_layout
from engine.engine import Engine


def all_text(layout):
    return " ".join(str(getattr(d, "text", "")) for d in layout.select({"type": Div}))


def sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def find_source(layout, key):
    for s in sources(layout):
        if key in s.data:
            return s
    raise AssertionError(f"no source with column {key}")


class TestWhatMatters(unittest.TestCase):
    def test_bar_click_selects_input(self):
        """AC7: clicking a bar selects that input for the curve."""
        storage = {}
        engine = Engine()
        layout, actions = what_matters_tab_layout(engine, storage)
        taps = list(layout.select({"type": TapTool}))
        self.assertTrue(taps, "bar plot needs a TapTool so a bar can be clicked")
        bar_src = find_source(layout, "mean")
        bar_src.data = {"input": ["a", "b"], "label": ["A", "B"],
                        "mean": [1.0, 0.5], "lower": [0.9, 0.4], "upper": [1.1, 0.6]}
        bar_src.selected.indices = [1]
        select = next(m for m in layout.select({"type": __import__("bokeh.models", fromlist=["Select"]).Select}))
        self.assertEqual(select.value, "b")

    def test_tab_builds_without_run(self):
        """AC1, AC8: the tab builds and refreshes without a forest, shows a message and trains nothing."""
        storage = {}
        layout, actions = what_matters_tab_layout(Engine(), storage)
        actions["refresh"]()
        self.assertIn("Train a forest first in the Train tab.", all_text(layout))
        self.assertNotIn("run", storage, "the What matters tab must not train or store a forest")
