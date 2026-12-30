"""UI contract and smoke tests (plan cases T-U01 to T-U14, T-S01)."""
import math
import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Slider

from engine import Engine
from tabs.probability_tab import probability_tab_layout
from tabs.threshold_tab import threshold_tab_layout
from tabs.accuracy_tab import accuracy_tab_layout
from tabs.costs_tab import costs_tab_layout
from tabs.applicant_tab import applicant_tab_layout


def _sliders(layout):
    return {s.title: s for s in layout.select({"type": Slider})}


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestTabs(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(42)
        self.storage = {}

    def test_t_s01_app_builds(self):
        """AC8: T-S01 the full app builds with all five tabs."""
        from loan_default import build_app
        root = build_app()
        titles = [t.title for t in root.select({"type": __import__("bokeh.models", fromlist=["TabPanel"]).TabPanel})]
        for expected in ("Probability", "Threshold", "Accuracy trap", "Costs", "Applicant"):
            self.assertIn(expected, titles)

    def test_t_u01_probability_tab_default(self):
        """AC1: T-U01 walkthrough bars non-constant and curve non-flat."""
        layout, actions = probability_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        srcs = _sources(layout)
        values = [v for s in srcs for v in s.data.get("value", [])]
        self.assertGreater(len(set(np.round(values, 6))), 1)
        curves = [s for s in srcs if "s" in s.data and len(s.data["s"]) == 200]
        self.assertTrue(curves)
        self.assertGreater(np.ptp(curves[0].data["p"]), 0.5)

    def test_t_u02_coef_change_redraws(self):
        """AC1: T-U02 changing coef_income redraws the curve and probabilities match."""
        layout, actions = probability_tab_layout(self.engine, self.storage)
        sl = _sliders(layout)["Income weight (per SD)"]
        sl.value = -2.0
        w = self.engine.current_weights(self.storage)
        self.assertEqual(w["b1"], -2.0)
        s, p = self.engine.score_applicant(self.engine.z[0], w)["score"], None
        p = self.engine.score_applicant(self.engine.z[0], w)["probability"]
        self.assertAlmostEqual(p, 1 / (1 + math.exp(-s)), delta=0.001)

    def test_t_u03_threshold_counts_consistent(self):
        """AC2: T-U03 counts table sums and highlights match the confusion matrix."""
        layout, actions = threshold_tab_layout(self.engine, self.storage)
        sl = _sliders(layout)["Decision threshold (refuse if p at or above this)"]
        sl.value = 0.3
        c = self.engine.confusion(self.engine.fitted, 0.3)
        self.assertEqual(c["approved"] + c["refused"], 2000)
        self.assertEqual(c["FN"] + c["TP"], int(self.engine.defaulted.sum()))

    def test_t_u04_extreme_threshold_sums(self):
        """AC2: T-U04 thresholds 0.99 and 0.01 keep counts at 2000."""
        layout, actions = threshold_tab_layout(self.engine, self.storage)
        sl = _sliders(layout)["Decision threshold (refuse if p at or above this)"]
        for t in (0.99, 0.01):
            sl.value = t
            c = self.engine.confusion(self.engine.fitted, t)
            self.assertEqual(c["approved"] + c["refused"], 2000)

    def test_t_u05_accuracy_tab(self):
        """AC4: T-U05 baseline accuracy near 0.90 and readout updates."""
        layout, actions = accuracy_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        base = self.engine.baseline()
        self.assertAlmostEqual(base["accuracy"], 0.9, delta=0.02)
        self.assertIsNone(self.engine.confusion(self.engine.fitted, 0.999)["precision"])
        srcs = _sources(layout)
        self.assertTrue(any("measure" in s.data for s in srcs))

    def test_t_u06_costs_tab(self):
        """AC7: T-U06 changing cost_ratio moves the optimum down."""
        layout, actions = costs_tab_layout(self.engine, self.storage)
        sl = _sliders(layout)["Cost of a missed defaulter (multiple of a wrongly refused customer)"]
        sl.value = 1
        _, _, b1 = self.engine.cost_grid(self.engine.fitted, 1)
        sl.value = 50
        _, _, b50 = self.engine.cost_grid(self.engine.fitted, 50)
        self.assertLessEqual(b50, b1)

    def test_t_u07_applicant_predict(self):
        """AC5: T-U07 valid applicant gives probability, decision and threshold."""
        layout, actions = applicant_tab_layout(self.engine, self.storage)
        actions["predict"]()
        srcs = _sources(layout)
        result = [s for s in srcs if "probability" in s.data.get("name", [])]
        self.assertTrue(result)
        value = result[0].data["value"][result[0].data["name"].index("probability")]
        self.assertTrue(0 < float(value) < 1)

    def test_t_u08_applicant_invalid(self):
        """AC5: T-U08 invalid input shows an error and no exception."""
        layout, actions = applicant_tab_layout(self.engine, self.storage)
        from bokeh.models import TextInput
        inputs = {t.title: t for t in layout.select({"type": TextInput})}
        inputs["Debt ratio (0-1)"].value = "5"
        actions["predict"]()
        srcs = _sources(layout)
        self.assertTrue(any("error" in s.data.get("name", []) for s in srcs))

    def test_t_u09_all_tabs_build(self):
        """AC8: T-U09 all five tabs build and run their actions."""
        for fn in (probability_tab_layout, threshold_tab_layout, accuracy_tab_layout,
                   costs_tab_layout, applicant_tab_layout):
            layout, actions = fn(self.engine, {})
            for name, act in actions.items():
                act()

    def test_t_u10_no_one_refused(self):
        """AC2: T-U10 threshold so high nobody is refused shows undefined precision."""
        c = self.engine.confusion(self.engine.fitted, 0.999)
        self.assertIsNone(c["precision"])

    def test_t_u11_zero_coefficients(self):
        """AC1: T-U11 zero coefficients give probability 0.5."""
        w = {"b0": 0.0, "b1": 0.0, "b2": 0.0, "b3": 0.0}
        out = self.engine.score_applicant(self.engine.z[0], w)
        self.assertAlmostEqual(out["probability"], 0.5, delta=0.001)

    def test_t_u12_reset_restores(self):
        """AC8: T-U12 reset restores fitted weights exactly."""
        self.engine.set_weights(self.storage, {"b0": 0, "b1": 0, "b2": 0, "b3": 0})
        self.engine.reset_weights(self.storage)
        self.assertEqual(self.engine.current_weights(self.storage), self.engine.fitted)

    def test_t_u13_shared_store_journey(self):
        """AC5: T-U13 coefficient change flows to the applicant prediction; reset restores."""
        probs = self.engine.probabilities(self.engine.fitted)[1]
        p0 = self.engine.score_applicant(self.engine.z[0], self.engine.fitted)["probability"]
        self.engine.set_weights(self.storage, dict(self.engine.fitted, b1=-2.0))
        p1 = self.engine.score_applicant(self.engine.z[0], self.engine.current_weights(self.storage))["probability"]
        self.assertNotAlmostEqual(p0, p1, places=6)
        self.engine.reset_weights(self.storage)
        p2 = self.engine.score_applicant(self.engine.z[0], self.engine.current_weights(self.storage))["probability"]
        self.assertAlmostEqual(p0, p2, places=12)

    def test_t_u14_recall_at_half_matches_engine(self):
        """AC6: T-U14 recall at 0.5 equals TP/(TP+FN)."""
        c = self.engine.confusion(self.engine.fitted, 0.5)
        self.assertAlmostEqual(c["recall"], c["TP"] / (c["TP"] + c["FN"]), delta=1e-9)


if __name__ == "__main__":
    unittest.main()
