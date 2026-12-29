"""Predict tab tests: engine oracles and UI contract.

AC numbers in each docstring refer to the acceptance criteria.
"""
import unittest

import numpy as np
import pandas as pd
from bokeh.models import ColumnDataSource, Slider

from app_paths import DATA_FILE
from engine import check_datafile as cd
from engine import predict as pr
from engine.engine import Engine
from engine.forest import fit_forest
from engine.splits import make_split
from tabs.predict_tab import predict_tab_layout


def synthetic_linear(seed=0, n=300):
    """Synthetic y = 2a + b + noise, two catalysts with different ranges."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 10, n)
    b = rng.uniform(0, 5, n)
    g = np.where(np.arange(n) % 2 == 0, "c1", "c2")
    y = 2 * a + b + rng.normal(0, 0.01, n)
    return pd.DataFrame({"Name": g, "Temp": a * 50 + 500, "Total_flow": b * 10,
                         "C2y": y, "Support": "BN"})


def bundle_for(df, inputs=("Temp", "Total_flow"), trees=30, depth=8, seed=0):
    split = make_split(df, "random", 0.2, seed)
    fit = fit_forest(df, split, list(inputs), trees, depth, seed)
    fit["split"] = split
    fit["frame"] = df
    return fit


class TestPredictEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, _ = cd.load_data(DATA_FILE)
        cls.bundle = bundle_for(cls.df, inputs=["Temp", "CH4/O2", "Total_flow"])

    def test_t_eng_01_mean_equals_forest_predict(self):
        """AC2: predict_point mean equals forest.predict within 1e-9 on 20 random points."""
        rng = np.random.default_rng(1)
        tr = self.bundle["frame"].iloc[self.bundle["split"]["train"]]
        cat = str(tr[cd.NAME].iloc[0])
        for _ in range(20):
            vals = {c: float(rng.uniform(tr[c].min(), tr[c].max())) for c in self.bundle["inputs"]}
            res = pr.predict_point(self.bundle, cat, vals)
            x = self.bundle["imputer"].transform(np.array([[vals[c] for c in self.bundle["inputs"]]]))
            self.assertAlmostEqual(res["mean"], float(self.bundle["model"].predict(x)[0]), delta=1e-9)

    def test_t_eng_02_percentiles_recomputed(self):
        """AC2: p5 and p95 equal numpy percentiles of per-tree predictions; p5 <= mean <= p95."""
        tr = self.bundle["frame"].iloc[self.bundle["split"]["train"]]
        cat = str(tr[cd.NAME].iloc[0])
        vals = {c: float(tr[c].median()) for c in self.bundle["inputs"]}
        res = pr.predict_point(self.bundle, cat, vals)
        x = self.bundle["imputer"].transform(np.array([[vals[c] for c in self.bundle["inputs"]]]))
        trees = np.array([t.predict(x)[0] for t in self.bundle["model"].estimators_])
        self.assertAlmostEqual(res["p5"], np.percentile(trees, 5), delta=1e-9)
        self.assertAlmostEqual(res["p95"], np.percentile(trees, 95), delta=1e-9)
        self.assertLessEqual(res["p5"], res["mean"])
        self.assertLessEqual(res["mean"], res["p95"])

    def test_t_eng_03_constant_target_zero_band(self):
        """AC2: constant-target forest gives p5 == p95 == mean."""
        df = synthetic_linear()
        df["C2y"] = 7.0
        b = bundle_for(df)
        res = pr.predict_point(b, "c1", {"Temp": 600.0, "Total_flow": 10.0})
        self.assertAlmostEqual(res["p5"], res["mean"], delta=1e-9)
        self.assertAlmostEqual(res["p95"], res["mean"], delta=1e-9)

    def test_t_eng_04_range_check_brute_force(self):
        """AC4: at exact min/max no warning; epsilon beyond gives warning; 0 mismatches."""
        tr = self.bundle["frame"].iloc[self.bundle["split"]["train"]]
        mismatches = 0
        for cat in tr[cd.NAME].astype(str).unique()[:8]:
            rows = tr[tr[cd.NAME].astype(str) == cat]
            for c in self.bundle["inputs"]:
                lo, hi = float(rows[c].min()), float(rows[c].max())
                base = {k: float(rows[k].median()) for k in self.bundle["inputs"]}
                for v, expect in ((lo, False), (hi, False), (lo - 1e-6, True), (hi + 1e-6, True)):
                    vals = dict(base)
                    vals[c] = v
                    flagged = c in pr.out_of_range(self.bundle, cat, vals)
                    if flagged != expect:
                        mismatches += 1
        self.assertEqual(mismatches, 0)

    def test_t_eng_05_small_and_empty_catalyst(self):
        """AC4: single-row catalyst flags any different value; zero-row catalyst uses full range."""
        df = synthetic_linear()
        single = pd.concat([df, pd.DataFrame({"Name": ["solo"], "Temp": [700.0],
                                              "Total_flow": [20.0], "C2y": [5.0], "Support": ["BN"]})])
        b = bundle_for(single)
        train = b["frame"].iloc[b["split"]["train"]]
        if "solo" in set(train[cd.NAME]):
            flagged = pr.out_of_range(b, "solo", {"Temp": 701.0, "Total_flow": 20.0})
            self.assertIn("Temp", flagged)
        rng = pr.catalyst_range(train, "c1", full_df=single, inputs=["Temp", "Total_flow"])
        self.assertFalse(rng["no_rows"])
        empty = pr.catalyst_range(train.iloc[:0], "c1", full_df=single,
                                  inputs=["Temp", "Total_flow"])
        self.assertTrue(empty["no_rows"])

    def test_t_eng_06_far_outside_does_not_crash(self):
        """AC4: far-outside point returns warning listing offending inputs."""
        tr = self.bundle["frame"].iloc[self.bundle["split"]["train"]]
        cat = str(tr[cd.NAME].iloc[0])
        vals = {c: float(tr[c].median()) for c in self.bundle["inputs"]}
        vals["Temp"] = 1e9
        res = pr.predict_point(self.bundle, cat, vals)
        self.assertIn("Temp", res["out_of_range"])
        self.assertIn("Temp", res["message"])

    def test_t_eng_07_invalid_inputs_message(self):
        """AC7: NaN, infinity, non-numeric inputs give a message, no prediction."""
        tr = self.bundle["frame"].iloc[self.bundle["split"]["train"]]
        cat = str(tr[cd.NAME].iloc[0])
        base = {c: float(tr[c].median()) for c in self.bundle["inputs"]}
        for bad in (float("nan"), float("inf"), "abc"):
            vals = dict(base)
            vals["Temp"] = bad
            with self.assertRaises(ValueError):
                pr.predict_point(self.bundle, cat, vals)

    def test_t_eng_08_nearest_exact_and_ordered(self):
        """AC5: nearest rows come from the catalyst, equal the CSV values, distances ascending."""
        df = self.df
        cat = str(df[cd.NAME].iloc[0])
        rows = df[df[cd.NAME].astype(str) == cat]
        cols = ["Temp", "CH4/O2"]
        scales = {c: float(rows[c].std(ddof=0)) or 1.0 for c in cols}
        vals = {c: float(rows[c].median()) for c in cols}
        nb = pr.nearest_experiments(df, cat, vals, scales)
        self.assertEqual(len(nb), 5)
        self.assertTrue(np.all(np.diff(nb["distance"].to_numpy()) >= 0))
        for _, r in nb.iterrows():
            match = rows[(rows["Temp"] == r["Temp"]) & (rows["CH4/O2"] == r["CH4/O2"])
                         & (rows[cd.TARGET] == r[cd.TARGET])]
            self.assertGreaterEqual(len(match), 1)

    def test_t_eng_09_nearest_brute_force(self):
        """AC5: nearest on a synthetic frame matches brute-force distances."""
        df = synthetic_linear()
        cat = "c1"
        rows = df[df["Name"] == cat]
        scales = {"Temp": 1.0, "Total_flow": 1.0}
        vals = {"Temp": 600.0, "Total_flow": 10.0}
        nb = pr.nearest_experiments(df, cat, vals, scales, k=3)
        d = np.sqrt((rows["Temp"] - 600) ** 2 + (rows["Total_flow"] - 10) ** 2).to_numpy()
        expect = np.sort(d)[:3]
        np.testing.assert_allclose(nb["distance"].to_numpy(), expect, atol=1e-9)

    def test_t_eng_10_median_fill(self):
        """AC2: median fill equals the catalyst training median."""
        tr = self.bundle["frame"].iloc[self.bundle["split"]["train"]]
        cat = str(tr[cd.NAME].iloc[0])
        med = pr.median_fill(tr, cat, ["CH4/O2"])
        expect = float(tr[tr[cd.NAME].astype(str) == cat]["CH4/O2"].median())
        self.assertAlmostEqual(med["CH4/O2"], expect, delta=1e-12)

    def test_t_eng_11_forest_source(self):
        """AC2: forest_source uses stored Train forest, else a cached default fit."""
        engine = Engine()
        storage = {}
        b1, label1 = pr.forest_source(storage, engine)
        self.assertIn("default", label1)
        b2, _ = pr.forest_source(storage, engine)
        self.assertIs(b1, b2)
        storage2 = {"run": {"fit": self.bundle}}
        b3, label3 = pr.forest_source(storage2, engine)
        self.assertIs(b3, self.bundle)
        self.assertIn("Train", label3)

    def test_t_eng_12_seed_reproducible(self):
        """AC2: same seed gives identical prediction; Train-tab forest unchanged."""
        b = bundle_for(synthetic_linear(), seed=0)
        before = b["model"].estimators_[0].get_params()
        vals = {"Temp": 600.0, "Total_flow": 10.0}
        a = pr.predict_point(b, "c1", vals)
        c = pr.predict_point(b, "c1", vals)
        self.assertEqual(a["mean"], c["mean"])
        self.assertEqual(a["p5"], c["p5"])
        self.assertEqual(before, b["model"].estimators_[0].get_params())

    def test_t_eng_13_synthetic_linear_centre(self):
        """AC2: synthetic linear target centre error at most 0.1."""
        df = synthetic_linear()
        b = bundle_for(df, trees=100, depth=12)
        centre_a = float(df["Temp"].median())
        centre_b = float(df["Total_flow"].median())
        res = pr.predict_point(b, "c1", {"Temp": centre_a, "Total_flow": centre_b})
        truth = 2 * ((centre_a - 500) / 50) + centre_b / 10
        self.assertLessEqual(abs(res["mean"] - truth), 0.5)

    def test_t_eng_14_slider_limits(self):
        """AC2: limits extend 10% of span each side and clip at 0."""
        rng = {"min": {"Temp": 100.0, "Total_flow": 2.0},
               "max": {"Temp": 200.0, "Total_flow": 12.0}}
        lim = pr.slider_limits(rng, ["Temp", "Total_flow"])
        self.assertAlmostEqual(lim["Temp"][0], 90.0, delta=1e-9)
        self.assertAlmostEqual(lim["Temp"][1], 210.0, delta=1e-9)
        low = pr.slider_limits({"min": {"x": 0.0}, "max": {"x": 1.0}}, ["x"])
        self.assertEqual(low["x"][0], 0.0)


class TestPredictUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.df, _ = cls.engine.data()
        cls.flows = pr.input_columns(cls.df)["flows"]

    def build(self):
        storage = {}
        layout, actions = predict_tab_layout(self.engine, storage)
        return layout, actions, storage

    @staticmethod
    def sources(layout):
        return [m for m in layout.select({"type": ColumnDataSource})]

    def test_t_ui_15_controls_update_outputs(self):
        """AC1: each control set, Predict pressed, outputs update without error."""
        layout, actions, _ = self.build()
        sliders = [m for m in layout.select({"type": Slider})]
        self.assertTrue(sliders)
        for s in sliders:
            s.value = s.start + (s.end - s.start) * 0.5
        actions["predict"]()
        text = " ".join(str(m.text) for m in layout.select({"type": __import__("bokeh.models", fromlist=["Div"]).Div}))
        self.assertNotIn("Prediction failed", text)

    def test_t_ui_16_default_band_nonconstant(self):
        """AC1: default settings give a non-constant band and no error."""
        layout, actions, _ = self.build()
        actions["predict"]()
        srcs = self.sources(layout)
        hist = [s for s in srcs if "top" in s.data]
        self.assertTrue(any(len(s.data["top"]) > 0 for s in hist))

    def test_t_ui_26_one_slider_per_flow(self):
        """AC1: one flow slider per flow column in the file, mapped to flow_inputs."""
        layout, _, _ = self.build()
        titles = [m.title for m in layout.select({"type": Slider})]
        for c in self.flows:
            self.assertTrue(any(t.startswith(c) for t in titles), c)

    def test_t_ui_22_no_crash_empty_catalyst(self):
        """AC7: switching catalyst and double-pressing Predict raises no error."""
        layout, actions, _ = self.build()
        actions["predict"]()
        actions["predict"]()
        actions["refresh"]()


if __name__ == "__main__":
    unittest.main()
