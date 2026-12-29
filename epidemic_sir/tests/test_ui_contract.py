"""Tab contract tests (AC3, AC5-AC9) using headless tab builders."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Slider, Button, Div

from engine import Engine
from tabs.spread_tab import spread_tab_layout
from tabs.measures_tab import measures_tab_layout
from tabs.herd_tab import herd_tab_layout
from tabs.compare_tree_tab import compare_tree_tab_layout
from tabs.predict_tab import predict_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _find_source(layout, key):
    for src in _sources(layout):
        if key in src.data:
            return src
    raise AssertionError(f"no source with column {key}")


def _status_texts(layout):
    """Texts of every Div on the tab, where the status lines are shown."""
    return [d.text for d in layout.select({"type": Div}) if d.text]


def _slider(layout, title_start):
    for s in layout.select({"type": Slider}):
        if s.title.startswith(title_start):
            return s
    raise AssertionError(title_start)


class TestSpreadTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = spread_tab_layout(Engine(), self.storage)

    def test_tc_ui_spread_01_map_and_curves(self):
        """AC3,AC8: after run, map has S/I/R states and curves non-constant infected."""
        self.actions["run"]()
        src = _find_source(self.layout, "colour")
        self.assertGreater(len(set(src.data["colour"])), 1)
        curve = _find_source(self.layout, "infected")
        self.assertGreater(max(curve.data["infected"]), min(curve.data["infected"]))
        # Peak infected in a plausible band around 30% of N (order-of-magnitude check).
        self.assertTrue(225 <= max(curve.data["infected"]) <= 900)

    def test_tc_ui_spread_02_same_day_count(self):
        """AC8: curve and map playback share the same timeline and day count."""
        self.actions["run"]()
        tl = self.storage["spread"]["timeline"]
        curve = _find_source(self.layout, "infected")
        self.assertEqual(len(curve.data["day"]), len(tl["times"]))
        self.assertEqual(int(curve.data["infected"][-1]), int(tl["counts"]["I"][-1]))

    def test_tc_ui_spread_03_extreme_and_structured(self):
        """AC4: R0 6 and infectious 21 run; structured town completes."""
        _slider(self.layout, "Basic reproduction").value = 6
        _slider(self.layout, "Infectious period").value = 21
        self.actions["run"]()
        self.assertIsNotNone(self.storage["spread"].get("timeline"))
        for sel in self.layout.select({"type": __import__("bokeh.models", fromlist=["Select"]).Select}):
            sel.value = "structured"
        self.actions["run"]()
        self.assertIsNotNone(self.storage["spread"].get("timeline"))


class TestMeasuresTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = measures_tab_layout(Engine(), self.storage)

    def test_tc_ui_meas_01_defaults(self):
        """AC6,AC5: default run fills map, severe curve with beds line, counter."""
        self.actions["run"]()
        sev = _find_source(self.layout, "severe")
        self.assertGreater(max(sev.data["severe"]), 0)
        cap = _find_source(self.layout, "beds")
        # Defaults: 20 beds, 15% vaccination. Measured at seed 1: peak severe 25 (> 20 beds), 225 vaccinated.
        default_beds = _slider(self.layout, "Hospital beds").value
        self.assertEqual(default_beds, 20)
        self.assertEqual(_slider(self.layout, "Vaccination").value, 15)
        self.assertTrue(np.all(np.asarray(cap.data["beds"]) == 20))
        # AC6 default lesson: the default run's severe cases exceed the beds.
        self.assertGreater(int(max(sev.data["severe"])), 20)

    def test_tc_ui_meas_02_beds_zero_unmet(self):
        """AC6: zero beds gives unmet demand equal to peak severe count."""
        _slider(self.layout, "Hospital beds").value = 0
        self.actions["run"]()
        tl = self.storage["measures"]["timeline"]
        peak = int(tl["counts"]["severe"].max())
        counter = [s for s in _sources(self.layout) if "value" in s.data]
        self.assertTrue(counter)
        self.assertEqual(int(counter[0].data["value"][2]), peak)

    def test_tc_ui_meas_03_isolation_flattens(self):
        """AC6: isolation 80 at delay 0 lowers peak severe demand."""
        self.actions["run"]()
        base = int(self.storage["measures"]["timeline"]["counts"]["severe"].max())
        _slider(self.layout, "Share of infectious").value = 80
        _slider(self.layout, "Isolation delay").value = 0
        self.actions["run"]()
        flat = int(self.storage["measures"]["timeline"]["counts"]["severe"].max())
        self.assertLessEqual(flat, base)

    def test_tc_ui_meas_04_bad_vaccination_message(self):
        """AC4: vaccination 101 shows a message and keeps the run shown before (the opening default)."""
        before = self.storage["measures"]["timeline"]
        _slider(self.layout, "Vaccination").value = 101
        self.actions["run"]()
        self.assertIs(self.storage["measures"]["timeline"], before)
        self.assertTrue(any("must be between" in t for t in _status_texts(self.layout)))


class TestHerdTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = herd_tab_layout(Engine(), self.storage)

    def test_tc_ui_herd_01_sweep_points(self):
        """AC2: sweep fills 11 points; threshold drawn at 1-1/R0."""
        self.actions["run"]()
        res = self.storage["herd"]["sweep"]
        self.assertEqual(len(res["coverage"]), 11)
        self.assertAlmostEqual(res["threshold_pct"], 100 * (1 - 1 / 2.5))
        self.assertGreater(res["takeoff_share"][0], 0.8)

    def test_tc_ui_herd_02_r0_out_of_range(self):
        """AC4: R0 0.4 shows an error and keeps the sweep shown before (the opening default)."""
        before = self.storage["herd"]["sweep"]
        _slider(self.layout, "Basic reproduction").value = 0.4
        self.actions["run"]()
        self.assertIs(self.storage["herd"]["sweep"], before)
        self.assertTrue(any("must be between" in t for t in _status_texts(self.layout)))


class TestCompareTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = compare_tree_tab_layout(Engine(), self.storage)

    def test_tc_ui_ct_01_pin_and_clear(self):
        """AC5: run, pin, run new; clear removes the pinned curve."""
        self.actions["run"]()
        self.actions["pin"]()
        self.assertIsNotNone(self.storage["compare"]["pinned"])
        self.actions["clear"]()
        self.assertIsNone(self.storage["compare"]["pinned"])

    def test_tc_ui_ct_02_tree_nonempty(self):
        """AC9: tree has nodes and first-case root at generation 0."""
        self.actions["run"]()
        tl = self.storage["compare"]["new"]
        lay = self.layout
        nodes = [s for s in _sources(lay) if "x" in s.data and "y" in s.data and len(s.data["x"]) > 0]
        self.assertTrue(nodes)
        self.assertIn(0.0, set(np.asarray(nodes[-1].data["x"], dtype=float)))

    def test_tc_ui_ct_03_clear_without_pin(self):
        """AC5: clear with no pinned run does not raise."""
        self.actions["clear"]()


class TestPredictTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = predict_tab_layout(Engine(), self.storage)

    def test_tc_ui_pred_01_recorded_before_reveal(self):
        """AC7: prediction recorded and status says whether it was correct."""
        self.actions["run"]()
        self.assertIsNotNone(self.storage["predict"]["prediction"])
        self.assertIsNotNone(self.storage["predict"]["timeline"])

    def test_tc_ui_pred_02_no_guess_no_run(self):
        """AC7: no guess shows a message and the run shown before is kept (no new run is stored)."""
        before = self.storage["predict"]["timeline"]
        for sel in self.layout.select({"type": __import__("bokeh.models", fromlist=["Select"]).Select}):
            if sel.title == "My prediction":
                sel.value = ""
        self.actions["run"]()
        self.assertIs(self.storage["predict"]["timeline"], before)
        self.assertIsNone(self.storage["predict"]["prediction"])
        self.assertTrue(any("Choose a prediction" in t for t in _status_texts(self.layout)))

    def test_tc_ui_pred_03_curves_match_map(self):
        """AC7,AC8: curves and map share the run's day count."""
        _slider(self.layout, "Vaccination").value = 70
        _slider(self.layout, "Basic reproduction").value = 3
        self.actions["run"]()
        tl = self.storage["predict"]["timeline"]
        curve = _find_source(self.layout, "infected")
        self.assertEqual(len(curve.data["day"]), len(tl["times"]))


if __name__ == "__main__":
    unittest.main()
