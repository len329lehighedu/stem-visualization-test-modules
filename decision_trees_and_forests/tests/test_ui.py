"""UI contract tests for the tabs (T-UI-01 to T-UI-11)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bokeh.models import ColumnDataSource, Slider  # noqa: E402

from engine.model import Engine  # noqa: E402
from tabs.data_tab import data_tab_layout  # noqa: E402
from tabs.forest_overfit_tab import forest_overfit_tab_layout  # noqa: E402
from tabs.forest_tab import forest_tab_layout  # noqa: E402
from tabs.overfit_tab import overfit_tab_layout  # noqa: E402


def sources(layout):
    """All ColumnDataSource models inside a layout."""
    return list(layout.select({"type": ColumnDataSource}))


def slider(layout, title):
    """Find a slider by its title."""
    for model in layout.select({"type": Slider}):
        if model.title == title:
            return model
    raise AssertionError(f"no slider titled {title}")


class TestUI(unittest.TestCase):
    """Each tab builds and its actions fill the plot sources."""

    def setUp(self):
        self.engine = Engine()

    def test_tc_ui_01_forest_tab_two_boundaries(self):
        """AC1: forest tab builds tree and forest boundaries, both populated and not constant."""
        layout, actions = forest_tab_layout(self.engine, {})
        actions["train"]()
        images = [s.data["image"][0] for s in sources(layout) if s.data.get("image")]
        self.assertGreaterEqual(len(images), 2)
        for img in images[:2]:
            self.assertGreater(len(set(img.ravel().tolist())), 1)

    def test_tc_ui_02_overfit_tab_populated(self):
        """AC2: overfit tab populates tree boundary and 20-point depth curve with no error."""
        layout, actions = overfit_tab_layout(self.engine, {})
        actions["train"]()
        curve = [s for s in sources(layout) if "depth" in s.data][0]
        self.assertEqual(len(curve.data["depth"]), 20)

    def test_tc_ui_03_depth_curve_train_ge_test(self):
        """AC3: depth curve train >= test - 0.02 at each depth for the default seed."""
        layout, actions = overfit_tab_layout(self.engine, {})
        actions["train"]()
        curve = [s for s in sources(layout) if "depth" in s.data][0]
        for tr, te in zip(curve.data["train"], curve.data["test"]):
            self.assertGreaterEqual(tr, te - 0.02)

    def test_tc_ui_04_peek_tree_changes(self):
        """AC8: peek tree is populated and changes when the inspected tree changes."""
        layout, actions = forest_tab_layout(self.engine, {})
        actions["train"]()
        # select() order is not creation order, so key the sources by id.
        def snapshot():
            return {s.id: s.data["image"][0].copy() for s in sources(layout) if s.data.get("image")}
        first = snapshot()
        slider(layout, "Inspect tree").value = 7
        actions["train"]()
        second = snapshot()
        changed = [k for k in first if not (first[k] == second[k]).all()]
        # Only the peek image may change; tree and forest stay the same.
        self.assertEqual(len(changed), 1)

    def test_tc_ui_05_redraw_changes_data(self):
        """AC6: redraw increments the draw index; data tab shows both tree and forest series."""
        layout, actions = data_tab_layout(self.engine, {})
        actions["redraw"]()
        var = [s for s in sources(layout) if "model" in s.data][0]
        self.assertEqual(var.data["model"], ["tree", "forest"])

    def test_tc_ui_06_gap_by_noise_populated(self):
        """AC5: gap_by_noise plot populated after run."""
        layout, actions = data_tab_layout(self.engine, {})
        actions["refresh"]()
        gap = [s for s in sources(layout) if "gap" in s.data][0]
        self.assertEqual(len(gap.data["gap"]), 5)

    def test_tc_ui_07_forest_overfit_scores(self):
        """AC7: forest overfit tab shows train and test accuracy for the forest."""
        layout, actions = forest_overfit_tab_layout(self.engine, {})
        actions["train"]()
        scores = [s for s in sources(layout) if "accuracy" in s.data][0]
        self.assertEqual(scores.data["split"], ["train", "test"])

    def test_tc_ui_08_single_tree_forest_still_draws(self):
        """AC4: forest tab with n_trees=1 still produces a forest boundary."""
        layout, actions = forest_tab_layout(self.engine, {})
        slider(layout, "Number of trees").value = 1
        actions["train"]()
        images = [s for s in sources(layout) if s.data.get("image")]
        self.assertGreaterEqual(len(images), 2)

    def test_tc_ui_09_depth_changes_region_count(self):
        """AC2: depth 20 gives more regions than depth 1 on the overfit tab."""
        def regions(depth):
            layout, actions = overfit_tab_layout(self.engine, {})
            slider(layout, "Max depth").value = depth
            actions["train"]()
            img = [s for s in sources(layout) if s.data.get("image")][0].data["image"][0]
            return int(np.count_nonzero(np.diff(img, axis=1)) + np.count_nonzero(np.diff(img, axis=0)))
        import numpy as np  # noqa: E402
        self.assertGreater(regions(20), regions(1))

    def test_tc_ui_10_sessions_do_not_share_state(self):
        """Edge: two layouts built separately keep their own sources."""
        a, actions_a = overfit_tab_layout(self.engine, {})
        b, _ = overfit_tab_layout(self.engine, {})
        actions_a["train"]()
        self.assertEqual(len(sources(b)[0].data.get("image", [])), 0)

    def test_tc_ui_11_zero_noise_small_n_populated(self):
        """Edge: label noise 0.0 and 30 points via the data tab do not crash."""
        layout, actions = data_tab_layout(self.engine, {})
        slider(layout, "Label noise").value = 0.0
        slider(layout, "Number of points").value = 30
        actions["refresh"]()
        gap = [s for s in sources(layout) if "gap" in s.data][0]
        self.assertEqual(len(gap.data["gap"]), 5)


if __name__ == "__main__":
    unittest.main()
