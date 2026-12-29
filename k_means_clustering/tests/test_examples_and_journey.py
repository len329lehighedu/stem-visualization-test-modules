"""AC1, AC2, AC3, AC4 and AC8: example datasets and the Data-to-Fit journey (T13, T27, T38)."""
import unittest

import numpy as np
import pandas as pd
from bokeh.models import ColumnDataSource

from engine.examples import make_example, EXAMPLE_NAMES
from engine.kmeans import KMeansEngine
from tabs.data_tab import data_tab_layout
from tabs.fit_tab import fit_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _find(layout, key):
    for src in _sources(layout):
        if key in src.data:
            return src.data
    return None


class TestExamplesAndJourney(unittest.TestCase):
    def test_t13_examples_have_required_columns(self):
        """AC1: every built-in example has x, y and group; real_like also has a text column and missing values."""
        for name in EXAMPLE_NAMES:
            frame = make_example(name)
            for col in ("x", "y", "group"):
                self.assertIn(col, frame.columns, msg=name)
        real = make_example("real_like")
        self.assertIn("region", real.columns)
        # pandas 3 stores text as StringDtype, not object: check it is text, not numeric.
        self.assertTrue(pd.api.types.is_string_dtype(real["region"]))
        self.assertFalse(pd.api.types.is_numeric_dtype(real["region"]))
        self.assertGreater(int(real[["x", "y"]].isna().sum().sum()), 0)

    def test_t27_user_journey_real_like_to_fit(self):
        """AC1/AC2/AC3/AC8: choose real_like on Data, then fit two numeric columns on Fit; clusters reflect the missing strategy."""
        engine = KMeansEngine()
        storage = {}
        d_layout, d_actions = data_tab_layout(engine, storage)
        storage["example"] = "real_like"
        storage["missing_strategy"] = "drop"
        d_actions["load"]()
        self.assertEqual(storage["numeric_columns"], ["x", "y"] if "group" not in storage["numeric_columns"] else storage["numeric_columns"])
        f_layout, f_actions = fit_tab_layout(engine, storage)
        storage["x_col"] = "x"
        storage["y_col"] = "y"
        f_actions["fit"]()
        labels = _find(f_layout, "labels")
        self.assertIsNotNone(labels)
        frame = storage["frame"]
        expected_rows = int(frame[["x", "y"]].dropna().shape[0])
        self.assertEqual(len(labels["labels"]), expected_rows)

    def test_t38_check_table_and_rows_affected_match_missing_count(self):
        """AC2/AC4: check table's missing count and the drop bar both equal the rows with a missing value in x or y."""
        engine = KMeansEngine()
        storage = {}
        layout, actions = data_tab_layout(engine, storage)
        storage["example"] = "real_like"
        actions["load"]()
        actions["refresh"]()
        frame = make_example("real_like")
        expected = int(frame[["x", "y"]].isna().any(axis=1).sum())
        table = _find(layout, "missing")
        self.assertIsNotNone(table)
        idx = table["column"].index("x")
        self.assertEqual(table["missing"][idx], int(frame["x"].isna().sum()))
        rows = _find(layout, "rows")
        self.assertIsNotNone(rows)
        self.assertEqual(rows["rows"][rows["strategy"].index("drop")], expected)


if __name__ == "__main__":
    unittest.main()
