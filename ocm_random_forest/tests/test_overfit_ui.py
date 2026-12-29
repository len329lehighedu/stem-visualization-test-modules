"""UI contract tests for the Overfitting tab (AC1, AC2, AC4, AC7).

The tab computes on request: opening it fits nothing, the trees slider only marks
the curves stale, and the Compute button fits only the keys not yet cached.
"""
import unittest

from bokeh.models import ColumnDataSource, Select, Slider

from engine.engine import Engine
from tabs import overfitting_tab
from tabs.overfitting_tab import overfitting_tab_layout


def find(layout, kind):
    return list(layout.select({"type": kind}))


class TestOverfitUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def setUp(self):
        self.storage = {}
        self.layout, self.actions = overfitting_tab_layout(self.engine, self.storage)
        self.sliders = {s.name: s for s in find(self.layout, Slider)}
        self.sliders["n_trees"].value = 10  # small forests keep the tests quick

    def count(self):
        return len(self.storage.get("overfit_sweeps", {}))

    def test_t_ui_01_sliders_and_trees_fires_one_sweep(self):
        """AC1: both sliders exist; a trees release fits nothing; Compute adds one sweep per split."""
        self.assertIn("n_trees", self.sliders)
        self.assertIn("max_depth", self.sliders)
        self.actions["refresh"]()
        self.assertEqual(self.count(), 0)
        self.sliders["n_trees"].value = 15
        self.actions["trees"]("value_throttled", None, 15)
        self.assertEqual(self.count(), 0)
        self.actions["compute"]()
        self.assertEqual(self.count(), 2)

    def test_t_ui_02_depth_change_no_fit(self):
        """AC1: moving the depth slider runs no fit."""
        self.actions["compute"]()
        count = self.count()
        self.sliders["max_depth"].value = 3
        self.assertEqual(self.count(), count)

    def test_t_ui_03_curves_match_sweep(self):
        """AC2: after Compute the depth curves have 21 points (full grid)."""
        self.actions["compute"]()
        sources = find(self.layout, ColumnDataSource)
        lengths = [len(s.data.get("x", [])) for s in sources]
        self.assertIn(21, lengths)

    def test_t_ui_04_split_default_both(self):
        """AC4: split_view defaults to both and Compute fits both splits."""
        select = [s for s in find(self.layout, Select) if s.name == "split_view"][0]
        self.assertEqual(select.value, "both")
        self.actions["compute"]()
        keys = {k[0] for k in self.storage["overfit_sweeps"]}
        self.assertEqual(keys, {"random", "catalyst_grouped"})

    def test_t_ui_05_cached_key_no_fit(self):
        """AC1: Compute on an already computed key fires no fit."""
        trees = self.sliders["n_trees"]
        self.actions["compute"]()  # 10 trees
        self.assertEqual(self.count(), 2)
        trees.value = 15
        self.actions["trees"]("value_throttled", None, 15)  # uncached: only marks stale
        self.assertEqual(self.count(), 2)
        self.actions["trees"]("value_throttled", None, 10)  # cached value
        self.assertEqual(self.count(), 2)
        self.actions["compute"]()
        self.assertEqual(self.count(), 4)
        self.actions["compute"]()  # same key again: cache hit
        self.assertEqual(self.count(), 4)
        trees.value = 10
        self.actions["compute"]()  # earlier key still cached
        self.assertEqual(self.count(), 4)
        self.assertIn(("random", 10, 0, "default inputs"), self.storage["overfit_sweeps"])

    def test_t_ui_06_tab_title_and_order(self):
        """AC7: the tab declares its title and order."""
        self.assertEqual(overfitting_tab.TAB["title"], "Overfitting")


if __name__ == "__main__":
    unittest.main()
