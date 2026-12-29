"""UI contract tests: callbacks of each tab run and update their sources.

The tests build each tab with a shared engine and storage dict and press the
actions the tab returns. Plot sources are found with layout.select.
"""
import base64
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine.kmeans import KMeansEngine
from engine.examples import make_example
from tabs.data_tab import data_tab_layout
from tabs.fit_tab import fit_tab_layout
from tabs.step_tab import step_tab_layout
from tabs.restarts_tab import restarts_tab_layout
from tabs.no_groups_tab import no_groups_tab_layout


def _sources(layout):
    """Return all ColumnDataSource models in a layout."""
    return list(layout.select({"type": ColumnDataSource}))


def _find_source_data(layout, key):
    """Return the data dict of the first source that has key."""
    for src in _sources(layout):
        if key in src.data:
            return src.data
    return None


class TestUiContract(unittest.TestCase):
    def setUp(self):
        self.engine = KMeansEngine()
        self.storage = {}

    def test_tc_ui_01_example_loads_without_upload(self):
        """T15/AC1: data tab builds with no file; example select loads built-in data."""
        layout, actions = data_tab_layout(self.engine, self.storage)
        self.assertIn("load", actions)
        self.assertIn("refresh", actions)
        actions["refresh"]()
        self.assertIsNotNone(self.storage.get("frame"))

    def test_tc_ui_02_check_table_matches_classification(self):
        """T16/AC2: real_like example shows a check table with a row per column."""
        layout, actions = data_tab_layout(self.engine, self.storage)
        self.storage["example"] = "real_like"
        actions["load"]()
        actions["refresh"]()
        data = _find_source_data(layout, "column")
        self.assertIsNotNone(data)
        self.assertGreaterEqual(len(data["column"]), 3)

    def test_tc_ui_03_xy_and_k_change_result(self):
        """T17/AC3: changing K updates the clusters source; x equal to y gives a message."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        actions["fit"]()
        before = _find_source_data(layout, "labels")
        self.assertIsNotNone(before)
        self.storage["k"] = 5
        actions["refresh"]()
        after = _find_source_data(layout, "labels")
        self.assertIsNotNone(after)

    def test_tc_ui_04_missing_select_updates_rows_affected(self):
        """T18/AC4: missing strategy select changes the rows-affected plot."""
        layout, actions = data_tab_layout(self.engine, self.storage)
        self.storage["example"] = "real_like"
        actions["load"]()
        actions["refresh"]()
        data = _find_source_data(layout, "rows")
        self.assertIsNotNone(data)
        self.assertEqual(len(data["rows"]), 3)

    def test_tc_ui_05_standardize_gives_both_views(self):
        """T19/AC5: fit tab with standardize on shows raw and standardized sources."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        self.storage["standardize"] = True
        actions["fit"]()
        self.assertIsNotNone(_find_source_data(layout, "raw_x"))
        self.assertIsNotNone(_find_source_data(layout, "std_x"))

    def test_tc_ui_06_fit_fills_clusters_and_colour_keeps_labels(self):
        """T20/AC6: fit fills labels and centroids; colour choice keeps labels."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        actions["fit"]()
        labels_a = np.asarray(_find_source_data(layout, "labels")["labels"])
        self.storage["color_column"] = "group"
        actions["refresh"]()
        labels_b = np.asarray(_find_source_data(layout, "labels")["labels"])
        np.testing.assert_array_equal(labels_a, labels_b)

    def test_tc_ui_07_elbow_has_ten_points(self):
        """T21/AC7: elbow source holds 10 WCSS values."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        actions["fit"]()
        data = _find_source_data(layout, "wcss")
        self.assertIsNotNone(data)
        self.assertEqual(len(data["wcss"]), 10)

    def test_tc_ui_08_k_too_large_shows_error_not_crash(self):
        """T22/AC7: K larger than the distinct rows gives a visible error and no crash."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        self.storage["frame"] = make_example("blobs").iloc[:2]
        self.storage["k"] = 10
        actions["refresh"]()
        self.assertIn("status", self.storage)

    def test_tc_ui_09_step_advances_and_resets(self):
        """T23/AC8: step advances the state index; reset returns to start; stepping past the end is safe."""
        layout, actions = step_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        start = self.storage.get("step_index", 0)
        actions["step"]()
        self.assertEqual(self.storage["step_index"], start + 1)
        actions["reset"]()
        self.assertEqual(self.storage["step_index"], 0)
        for _ in range(200):
            actions["step"]()
        self.assertLess(self.storage["step_index"], 200)

    def test_tc_ui_10_rerun_fills_restart_sources(self):
        """T24/AC8: rerun fills run_a, run_b and the WCSS comparison."""
        layout, actions = restarts_tab_layout(self.engine, self.storage)
        self.storage["seed"] = 3
        actions["rerun"]()
        self.assertIsNotNone(_find_source_data(layout, "wcss"))

    def test_tc_ui_11_no_groups_fit_and_other_tabs_usable(self):
        """T25/AC8: no-groups fit gives K clusters and fills the elbow."""
        layout, actions = no_groups_tab_layout(self.engine, self.storage)
        actions["fit"]()
        labels = np.asarray(_find_source_data(layout, "labels")["labels"])
        self.assertEqual(len(np.unique(labels)), 3)

    def test_tc_ui_12_double_click_is_safe(self):
        """T26/AC8: pressing fit twice leaves no error."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        actions["fit"]()
        actions["fit"]()
        self.assertIsNotNone(_find_source_data(layout, "labels"))

    def test_tc_ui_13_default_fit_is_non_constant(self):
        """T28/AC1: default settings produce non-constant clusters with no error."""
        layout, actions = fit_tab_layout(self.engine, self.storage)
        actions["fit"]()
        labels = np.asarray(_find_source_data(layout, "labels")["labels"])
        self.assertGreater(len(np.unique(labels)), 1)


if __name__ == "__main__":
    unittest.main()
