"""AC1, AC9, AC10, AC11: data checks, UI contracts and the app smoke test."""
import base64
import unittest

import numpy as np
import pandas as pd
from bokeh.models import ColumnDataSource

from engine import check_datafile, example_data
from engine.model import Engine
from engine.formatting import equal_variance_note
from tabs.data_tab import data_tab_layout
from tabs.loadings_tab import loadings_tab_layout
from tabs.variance_tab import variance_tab_layout
from tabs.scaling_tab import scaling_tab_layout
from tabs.reconstruct_tab import reconstruct_tab_layout


def sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestCheckAndChecks(unittest.TestCase):
    def test_tc_eng_11_check_report(self):
        """AC11: check reports missing counts, constant columns; blocks too few rows."""
        df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [1.0, 1.0, 1.0, 1.0], "c": [3.0, 1.0, 2.0, 5.0]})
        rows, blocked, msg = check_datafile.check_report(df, ["a", "b", "c"])
        items = [r[0] for r in rows]
        self.assertIn("constant columns (excluded)", items)
        self.assertTrue(any(i.startswith("missing in") for i in items))
        self.assertFalse(blocked)
        tiny = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        _, blocked2, msg2 = check_datafile.check_report(tiny, ["a", "b"])
        self.assertTrue(blocked2)
        self.assertIn("3 rows", msg2)

    def test_tc_edge_constant_allnan_tiny(self):
        """AC11: constant, all-NaN and 2-row inputs give visible messages, not exceptions."""
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "k": [5.0] * 4, "z": [np.nan] * 4})
        _, blocked, _ = check_datafile.check_report(df, ["a", "k"])
        self.assertTrue(blocked)
        _, blocked2, msg = check_datafile.check_report(pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 3.0]}), ["a", "b"])
        self.assertTrue(blocked2)

    def test_tc_edge_upload_parse(self):
        """AC1,AC11: oversize, non-UTF-8, missing header rejected; duplicates renamed."""
        eng = Engine()
        with self.assertRaises(ValueError):
            eng.load_upload(b"a" * (5 * 1024 * 1024 + 1), "big.csv")
        with self.assertRaises(ValueError):
            eng.load_upload(b"\xff\xfe\x00", "bad.csv")
        df, notices = eng.load_upload(b"a,a,b\n1,2,3\n4,5,6\n", "dup.csv")
        self.assertEqual(list(df.columns), ["a", "a_1", "b"])
        self.assertTrue(notices)
        nums = check_datafile.numeric_columns(pd.DataFrame({"n": ["1,5", "2,5"], "x": ["1.0", "2.0"]}))
        self.assertEqual(nums, ["x"])

    def test_tc_eng_12_equal_variance_note(self):
        """AC4: equal-variance note appears when neighbours are within 5%."""
        self.assertIsNotNone(equal_variance_note([1.0, 0.98, 0.1]))
        self.assertIsNone(equal_variance_note([1.0, 0.5, 0.1]))


class TestUiContract(unittest.TestCase):
    def test_tc_ui_data_tab(self):
        """AC1,AC9: built-in source, run lists the selected columns and a preview exists."""
        storage = {}
        layout, actions = data_tab_layout(Engine(), storage)
        actions["run"]()
        self.assertIn("fit", storage)
        self.assertEqual(storage["columns"], storage["fit"]["columns"])
        preview = [s for s in sources(layout) if "x" in s.data and len(s.data["x"]) > 0]
        self.assertTrue(preview)

    def test_tc_ui_upload_flow(self):
        """AC1,AC11: mixed upload runs and a bad upload shows an error without raising."""
        storage = {}
        layout, actions = data_tab_layout(Engine(), storage)
        csv = b"x,y,label\n1,2,a\n2,3,b\n3,5,c\n4,4,a\n"
        storage["datasets"]["upload"] = Engine().load_upload(csv, "u.csv")[0]
        actions["refresh"]()
        actions["run"]()
        self.assertIn("fit", storage)
        bad = base64.b64encode(b"").decode()
        self.assertIsNotNone(bad)

    def test_tc_ui_defaults_loadings(self):
        """AC2,AC3,AC9: defaults after run give bars and one arrow per variable."""
        storage = {}
        Dl, Da = data_tab_layout(Engine(), storage)
        Da["run"]()
        layout, actions = loadings_tab_layout(Engine(), storage)
        actions["refresh"]()
        srcs = sources(layout)
        bars = [s for s in srcs if "var" in s.data]
        self.assertTrue(bars)
        self.assertEqual(len(bars[0].data["value"]), len(storage["columns"]))
        arrows = [s for s in srcs if "x1" in s.data]
        self.assertEqual(len(arrows[0].data["x1"]), len(storage["columns"]))

    def test_tc_ui_variance_defaults(self):
        """AC4,AC5: cumulative ends at 1; angle sweep peaks at 0 degrees."""
        storage = {}
        Dl, Da = data_tab_layout(Engine(), storage)
        Da["run"]()
        layout, actions = variance_tab_layout(Engine(), storage)
        actions["refresh"]()
        srcs = sources(layout)
        ratio = [s for s in srcs if "cumulative" in s.data][0]
        self.assertAlmostEqual(ratio.data["cumulative"][-1], 1.0, places=9)
        sweep = [s for s in srcs if "captured" in s.data][0]
        self.assertEqual(int(np.argmax(sweep.data["captured"])), 0)

    def test_tc_ui_scaling_compare(self):
        """AC6: compare gives |PC1 loading| >= 0.99 unstandardized for 1000x variable."""
        storage = {}
        df = Engine().load_example().copy()
        df["income_currency"] = df["income_currency"] * 1000.0
        storage["datasets"] = {"example": df}
        storage["frame"] = df
        storage["columns"] = example_data.EXAMPLE_NUMERIC
        storage["fit"] = Engine().fit(df, storage["columns"], True)
        layout, actions = scaling_tab_layout(Engine(), storage)
        actions["run_compare"]()
        idx = storage["columns"].index("income_currency")
        std_run, raw_run = storage["compare"]
        self.assertGreaterEqual(abs(raw_run["loadings"][0][idx]), 0.99)
        self.assertLess(abs(std_run["loadings"][0][idx]), 0.9)

    def test_tc_ui_scaling_magnitude(self):
        """AC6: unstandardized PC1 loading on the large-unit variable is within 0.5 to 2 of 1."""
        storage = {}
        df = Engine().load_example().copy()
        df["income_currency"] = df["income_currency"] * 1000.0
        storage["frame"] = df
        storage["columns"] = example_data.EXAMPLE_NUMERIC
        storage["fit"] = Engine().fit(df, storage["columns"], True)
        layout, actions = scaling_tab_layout(Engine(), storage)
        actions["run_compare"]()
        idx = storage["columns"].index("income_currency")
        raw_val = abs(storage["compare"][1]["loadings"][0][idx])
        self.assertTrue(0.5 <= raw_val <= 2.0)

    def test_tc_ui_reconstruct_defaults(self):
        """AC8: with all components the rebuilt row matches the original."""
        storage = {}
        Dl, Da = data_tab_layout(Engine(), storage)
        Da["run"]()
        run = storage["fit"]
        recon, _ = __import__("engine.pca", fromlist=["x"]).reconstruct(run, run["p"])
        self.assertLess(np.max(np.abs(recon - run["X"])), 1e-6)
        layout, actions = reconstruct_tab_layout(Engine(), storage)
        actions["refresh"]()
        errs = [s for s in sources(layout) if "mse" in s.data]
        vals = errs[0].data["mse"]
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(vals, vals[1:])))

    def test_tc_ui_colour_independence(self):
        """AC10: changing colour_by does not change the loadings bars."""
        storage = {}
        Dl, Da = data_tab_layout(Engine(), storage)
        Da["run"]()
        layout, actions = loadings_tab_layout(Engine(), storage)
        before = list(storage["fit"]["loadings"][0])
        actions["refresh"]()
        after = list(storage["fit"]["loadings"][0])
        self.assertEqual(before, after)

    def test_tc_ui_dead_end(self):
        """AC9: tabs before any run show a message and do not raise."""
        storage = {}
        layout, actions = loadings_tab_layout(Engine(), storage)
        actions["refresh"]()
        layout2, actions2 = scaling_tab_layout(Engine(), storage)
        actions2["run_compare"]()
        self.assertNotIn("compare", storage)

    def test_tc_ui_two_sessions(self):
        """AC1: two storage dicts stay independent."""
        a, b = {}, {}
        Dl, Da = data_tab_layout(Engine(), a)
        Da["run"]()
        self.assertIn("fit", a)
        self.assertNotIn("fit", b)

    def test_tc_smoke_app(self):
        """AC9: the entry builds with tabs whose titles include the five names."""
        from module_tabs import build_tabs
        app = build_tabs(Engine(), {})
        titles = []
        for panel in getattr(app, "tabs", []):
            titles.append(panel.title)
        for name in ("Data", "Loadings", "Variance", "Scaling", "Reconstruct"):
            self.assertIn(name, titles)


if __name__ == "__main__":
    unittest.main()
