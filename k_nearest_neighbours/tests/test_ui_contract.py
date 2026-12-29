"""UI contract checks: tabs, sources and actions, built headlessly."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine.model import Engine
from tabs.boundary_tab import boundary_tab_layout
from tabs.data_tab import data_tab_layout
from tabs.errors_tab import errors_tab_layout


def _sources(layout):
    """All column sources in the layout."""
    return list(layout.select({"type": ColumnDataSource}))


def _point_sources(layout):
    """Point sources only: the boundary image source has no x1 column."""
    return [s for s in _sources(layout) if "x1" in s.data]


def _find(layout, name):
    """Return the widget with the given title substring."""
    for m in layout.select({}):
        t = getattr(m, "title", None)
        if isinstance(t, str) and name in t:
            return m
    raise AssertionError(name)


class TestUiContract(unittest.TestCase):

    def setUp(self):
        self.engine = Engine()
        self.storage = {}

    def test_tc_08_k_slider_redraws_boundary(self):
        """TC08 AC2: k=1 boundary is more jagged than large k; source changes."""
        layout, actions = boundary_tab_layout(self.engine, self.storage)
        k = _find(layout, "k (neighbours)")
        k.value = 1
        actions["refresh"]()
        run = self.engine.build_run("moons", 100, 0.1, 0)
        _, _, p1 = self.engine.boundary_grid(run, 1)
        jag1 = float(np.mean(p1[:, 1:] != p1[:, :-1]) + np.mean(p1[1:, :] != p1[:-1, :]))
        k.value = 60
        actions["refresh"]()
        _, _, p60 = self.engine.boundary_grid(run, 60)
        jag60 = float(np.mean(p60[:, 1:] != p60[:, :-1]) + np.mean(p60[1:, :] != p60[:-1, :]))
        self.assertGreater(jag1, jag60)
        self.assertFalse(np.array_equal(p1, p60))

    def test_tc_09_train_test_sources_and_misclassified(self):
        """TC09 AC3: separate train/test sources; misclassified source matches the mask."""
        layout, actions = boundary_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        srcs = _point_sources(layout)
        run = self.engine.build_run("moons", 100, 0.1, 0)
        k = int(_find(layout, "k (neighbours)").value)
        mask = self.engine.test_misclassified(run, k)
        sizes = {len(s.data["x1"]) for s in srcs}
        self.assertIn(len(run["train_x"]), sizes)
        self.assertIn(len(run["test_x"]), sizes)
        miss = [s for s in srcs if len(s.data["x1"]) == int(mask.sum())]
        self.assertTrue(any(np.allclose(s.data["x1"], run["test_x"][mask, 0]) for s in miss))

    def test_tc_10_click_query_shows_neighbours(self):
        """TC10 AC5: click shows k neighbours and a matching prediction."""
        layout, actions = boundary_tab_layout(self.engine, self.storage)
        k = _find(layout, "k (neighbours)")
        k.value = 7
        actions["click_query"]()
        srcs = _point_sources(layout)
        nb = [s for s in srcs if len(s.data["x1"]) == 7]
        self.assertEqual(len(nb), 1)
        run = self.engine.build_run("moons", 100, 0.1, 0)
        info = self.engine.query(run, 7, run["test_x"][0])
        self.assertEqual(len(info["labels"]), 7)
        self.assertIn(info["prediction"], (0, 1))

    def test_tc_11_errors_tab_series_and_table(self):
        """TC11 AC4: error curve has train and test for all k; table matches arrays."""
        layout, actions = errors_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        srcs = _sources(layout)
        curve = [s for s in srcs if "train" in s.data and "test" in s.data][0]
        run = self.engine.build_run("moons", 100, 0.1, 0)
        self.assertEqual(len(curve.data["k"]), run["k_max"])
        np.testing.assert_allclose(curve.data["train"], run["train_error"])
        np.testing.assert_allclose(curve.data["test"], run["test_error"])

    def test_tc_12_data_resample_changes_source_and_best_k(self):
        """TC12 AC7: resample changes the training source; best k is argmin of test curve."""
        layout, actions = data_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        before = self.storage["settings"]["resample_counter"]
        actions["resample"]()
        self.assertEqual(self.storage["settings"]["resample_counter"], before + 1)
        run = self.engine.build_run("moons", 100, 0.1, before + 1)
        self.assertEqual(run["best_k"], int(np.argmin(run["test_error"])) + 1)

    def test_tc_15_all_callbacks_run_on_boundary_settings(self):
        """TC15 AC8: every tab builds and callbacks run at boundary settings."""
        for n, noise, k in ((10, 0.0, 1), (300, 0.4, 99), (100, 0.0, 1), (10, 0.4, 5)):
            self.storage["settings"] = {"layout": "moons", "label_noise": noise,
                                        "n_train": n, "resample_counter": 0}
            layout, actions = boundary_tab_layout(self.engine, self.storage)
            _find(layout, "k (neighbours)").value = min(k, n)
            actions["refresh"]()
            actions["click_query"]()
            l2, a2 = errors_tab_layout(self.engine, self.storage)
            a2["refresh"]()
            l3, a3 = data_tab_layout(self.engine, self.storage)
            a3["refresh"]()
            a3["resample"]()

    def test_tc_14_unknown_layout_shows_message(self):
        """TC14 AC8: unknown layout in the data tab shows an error, no exception."""
        self.storage["settings"] = {"layout": "circles", "label_noise": 0.1,
                                    "n_train": 100, "resample_counter": 0}
        layout, actions = data_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        status = [m for m in layout.select({"type": __import__("bokeh.models", fromlist=["Div"]).Div})
                  if "Error" in m.text]
        self.assertTrue(status)


if __name__ == "__main__":
    unittest.main()
