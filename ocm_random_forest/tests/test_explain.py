"""Engine tests for the What matters feature (engine/explain.py, engine/labels.py).

AC numbers in each docstring refer to the acceptance criteria.
"""
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

from engine import explain
from engine.labels import readable_label
from engine.metrics import permutation_importances


def make_state(seed=0, n=600, noise_inputs=3):
    """Forest state as the Train tab stores it: y = 3*x1 + noise, plus pure-noise inputs."""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 1, n)
    cols = {"x1": x1}
    for k in range(noise_inputs):
        cols[f"x{k + 2}"] = rng.uniform(0, 1, n)
    y = 3 * x1 + rng.normal(0, 0.1, n)
    frame = pd.DataFrame(cols)
    frame["C2y"] = y
    inputs = list(cols)
    idx = rng.permutation(n)
    tr, va, te = np.sort(idx[:360]), np.sort(idx[360:480]), np.sort(idx[480:])
    split = {"train": tr, "validation": va, "test": te}
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X = frame[inputs].to_numpy(float)
    X_tr = imputer.fit_transform(X[tr])
    model = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=seed, n_jobs=1)
    model.fit(X_tr, y[tr])
    fit = {"model": model, "imputer": imputer, "inputs": inputs}
    return {"model": model, "frame": frame, "split": split, "fit": fit, "seed": seed}


class TestExplain(unittest.TestCase):
    def test_e1_mean_and_std_ddof1(self):
        """AC2: validation_importance returns mean and std (ddof=1) over seeded shuffles; same seed identical, other seed differs."""
        st = make_state()
        a = explain.validation_importance(st, 5, 0)
        explain._CACHE.clear()
        b = explain.validation_importance(st, 5, 0)
        explain._CACHE.clear()
        c = explain.validation_importance(st, 5, 1)
        self.assertEqual(a["importances"]["x1"]["per_repeat"], b["importances"]["x1"]["per_repeat"])
        self.assertNotEqual(a["importances"]["x1"]["per_repeat"], c["importances"]["x1"]["per_repeat"])
        per = np.array(a["importances"]["x1"]["per_repeat"])
        self.assertAlmostEqual(a["importances"]["x1"]["std"], per.std(ddof=1), delta=1e-12)

    def test_e2_validation_only(self):
        """AC2,AC8: changing training rows alone leaves importance unchanged; no test row enters."""
        st = make_state()
        explain._CACHE.clear()
        a = explain.validation_importance(st, 4, 0)
        st2 = make_state()
        st2["split"] = dict(st["split"])
        tr = st2["split"]["train"]
        st2["frame"].loc[tr, "C2y"] = 0.0
        explain._CACHE.clear()
        b = explain.validation_importance(st2, 4, 0)
        self.assertAlmostEqual(a["baseline_mae"], b["baseline_mae"], delta=1e-12)
        self.assertEqual(a["importances"]["x1"]["per_repeat"], b["importances"]["x1"]["per_repeat"])

    def test_e3_cache_by_forest_and_repeats(self):
        """AC2: a second call with the same arguments returns the cached object."""
        st = make_state()
        explain._CACHE.clear()
        a = explain.validation_importance(st, 3, 0)
        b = explain.validation_importance(st, 3, 0)
        self.assertIs(a, b)

    def test_e4_grid_range_and_average_equals_mean(self):
        """AC5: grid lies within training min and max; average equals mean of individual curves within 1e-9."""
        st = make_state()
        res = explain.partial_dependence(st, "x1", seed=0)
        tr = st["frame"][st["fit"]["inputs"]].to_numpy(float)[st["split"]["train"]][:, 0]
        self.assertGreaterEqual(res["grid"][0], tr.min() - 1e-12)
        self.assertLessEqual(res["grid"][-1], tr.max() + 1e-12)
        np.testing.assert_allclose(res["average"], res["individual"].mean(axis=0), atol=1e-9)
        self.assertLess(res["check"], 1e-9)

    def test_e5_monotone_increasing(self):
        """AC5: on y = 2*x1 the average PD curve is strictly increasing over the grid."""
        rng = np.random.default_rng(0)
        n = 600
        x1 = rng.uniform(0, 1, n)
        frame = pd.DataFrame({"x1": x1, "x2": rng.uniform(0, 1, n)})
        frame["C2y"] = 2 * x1 + rng.normal(0, 0.05, n)
        idx = rng.permutation(n)
        split = {"train": np.sort(idx[:360]), "validation": np.sort(idx[360:480]),
                 "test": np.sort(idx[480:])}
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        X = frame[["x1", "x2"]].to_numpy(float)
        imputer.fit(X[split["train"]])
        model = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=0, n_jobs=1)
        model.fit(imputer.transform(X[split["train"]]), frame["C2y"].to_numpy(float)[split["train"]])
        st = {"model": model, "frame": frame, "split": split,
              "fit": {"model": model, "imputer": imputer, "inputs": ["x1", "x2"]}}
        res = explain.partial_dependence(st, "x1", grid_points=40, seed=0)
        self.assertTrue(np.all(np.diff(res["average"]) > 0))

    def test_e6_curve_shape_and_max_rows(self):
        """AC5: individual matrix has shape (rows <= 200, grid_points), uses at most max_rows rows."""
        st = make_state(n=900)
        res = explain.partial_dependence(st, "x1", grid_points=25, max_rows=200, seed=0)
        rows, grid = res["individual"].shape
        self.assertLessEqual(rows, 200)
        self.assertEqual(grid, 25)
        self.assertEqual(rows, 200)

    def test_e7_density_gap_detected(self):
        """AC6: evenly spread values give no gap; an empty region wider than 10% of the range gives a gap."""
        grid = np.linspace(0, 1, 41)
        even = np.linspace(0, 1, 101)
        self.assertEqual(explain.density_gaps(even, [], grid), [])
        sparse = np.concatenate([np.linspace(0, 0.3, 40), np.linspace(0.7, 1, 40)])
        gaps = explain.density_gaps(sparse, [], grid)
        self.assertEqual(len(gaps), 1)
        low, high = gaps[0]
        self.assertAlmostEqual(low, 0.3, delta=0.02)
        self.assertAlmostEqual(high, 0.7, delta=0.02)
        self.assertGreater(high - low, 0.1)

    def test_e8_full_coverage_and_no_values(self):
        """AC6: a fully covered grid gives an empty list; no values at all gives the full range as one gap."""
        grid = np.linspace(0, 1, 41)
        self.assertEqual(explain.density_gaps(np.linspace(0, 1, 500), [], grid), [])
        gaps = explain.density_gaps([], [], grid)
        self.assertEqual(gaps, [(0.0, 1.0)])

    def test_e9_readable_label(self):
        """AC3,F3: known OCM columns get a name with unit; unknown columns get a cleaned name without unit."""
        self.assertEqual(readable_label("Temp"), "temperature in °C")
        self.assertNotEqual(readable_label("CH4/O2"), "CH4/O2")
        unknown = readable_label("my_weird_col")
        self.assertNotIn("_", unknown)
        self.assertNotIn("in °C", unknown)

    def test_e10_importance_rank_ties_stable(self):
        """AC3: importance_rank sorts descending and keeps ties in their input order."""
        imps = {"a": {"mean": 0.5}, "b": {"mean": 0.9}, "c": {"mean": 0.5}, "d": {"mean": 0.1}}
        self.assertEqual(explain.importance_rank(imps), ["b", "a", "c", "d"])

    def test_e11_zero_variance_skipped(self):
        """AC8: a constant input is skipped with a message and no exception."""
        st = make_state()
        st["frame"]["x2"] = 0.5
        explain._CACHE.clear()
        res = explain.validation_importance(st, 3, 0)
        self.assertIn("x2", res["skipped"])
        self.assertNotIn("x2", res["importances"])
        pd_res = explain.partial_dependence(st, "x2", seed=0)
        self.assertIn("message", pd_res)

    def test_e12_fewer_than_two_validation_rows(self):
        """AC8: a validation split of fewer than 2 rows returns a message, not a crash."""
        st = make_state()
        st["split"]["validation"] = np.array([0])
        explain._CACHE.clear()
        res = explain.validation_importance(st, 3, 0)
        self.assertIn("message", res)

    def test_e13_no_forest_message(self):
        """AC8: no trained forest gives 'Train a forest first' rather than raising."""
        self.assertEqual(explain.validation_importance(None, 3, 0)["message"], "Train a forest first.")
        self.assertEqual(explain.partial_dependence({}, "x1")["message"], "Train a forest first.")

    def test_e14_existing_metrics_unchanged(self):
        """AC2,AC8: existing permutation_importances in engine/metrics.py still returns the same values for a fixed seed."""
        st = make_state()
        X = st["fit"]["imputer"].transform(st["frame"][st["fit"]["inputs"]].to_numpy(float)[st["split"]["validation"]])
        y = st["frame"]["C2y"].to_numpy(float)[st["split"]["validation"]]
        a = permutation_importances(st["model"], X, y, 0)
        b = permutation_importance(st["model"], X, y, n_repeats=5, random_state=0, n_jobs=-1).importances_mean
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_o1_independent_recomputation(self):
        """AC2: mean and std match an independent numpy recomputation within 1e-6 on a fixed seed."""
        st = make_state()
        explain._CACHE.clear()
        res = explain.validation_importance(st, 4, 0)
        X = st["fit"]["imputer"].transform(st["frame"][st["fit"]["inputs"]].to_numpy(float)[st["split"]["validation"]])
        y = st["frame"]["C2y"].to_numpy(float)[st["split"]["validation"]]
        base = mean_absolute_error(y, st["model"].predict(X))
        rng = np.random.default_rng(0)
        for j, name in enumerate(st["fit"]["inputs"]):
            rises = []
            for _ in range(4):
                Xp = X.copy()
                order = rng.permutation(len(Xp))
                Xp[:, j] = Xp[order, j]
                rises.append(mean_absolute_error(y, st["model"].predict(Xp)) - base)
            rises = np.array(rises)
            self.assertAlmostEqual(res["importances"][name]["mean"], rises.mean(), delta=1e-6)
            self.assertAlmostEqual(res["importances"][name]["std"], rises.std(ddof=1), delta=1e-6)

    def test_o2_synthetic_ranking_over_seeds(self):
        """AC2: x1 ranks first in at least 90% of 20 seeds; noise inputs under 10% of x1's mean."""
        first = 0
        for seed in range(20):
            st = make_state(seed=seed)
            explain._CACHE.clear()
            res = explain.validation_importance(st, 5, seed)
            rank = explain.importance_rank(res["importances"])
            if rank[0] == "x1":
                first += 1
            x1 = res["importances"]["x1"]["mean"]
            for noise in ["x2", "x3", "x4"]:
                self.assertLess(abs(res["importances"][noise]["mean"]), 0.1 * x1)
        self.assertGreaterEqual(first, 18)

    def test_o3_x1_magnitude(self):
        """AC2: x1 importance on y = 3*x1 + noise lies in a factor-of-two band around 0.6."""
        st = make_state()
        explain._CACHE.clear()
        res = explain.validation_importance(st, 10, 0)
        self.assertGreater(res["importances"]["x1"]["mean"], 0.3)
        self.assertLess(res["importances"]["x1"]["mean"], 1.2)

    def test_o4_pd_monotone_slope_band(self):
        """AC5: on y = 2*x1 the PD rise from first to last grid point lies in 1.0 to 4.0."""
        st = make_state()
        rng = np.random.default_rng(1)
        n = len(st["frame"])
        st["frame"]["C2y"] = 2 * st["frame"]["x1"].to_numpy() + rng.normal(0, 0.05, n)
        model = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=0, n_jobs=1)
        model.fit(st["fit"]["imputer"].transform(st["frame"][st["fit"]["inputs"]].to_numpy(float)[st["split"]["train"]]),
                  st["frame"]["C2y"].to_numpy(float)[st["split"]["train"]])
        st["model"] = model
        st["fit"]["model"] = model
        res = explain.partial_dependence(st, "x1", seed=0)
        rise = res["average"][-1] - res["average"][0]
        self.assertGreater(rise, 1.0)
        self.assertLess(rise, 4.0)

    def test_o5_pd_average_equals_mean(self):
        """AC5: average equals the mean of individual curves at every grid point within 1e-9."""
        st = make_state()
        res = explain.partial_dependence(st, "x1", seed=0)
        for g in range(len(res["grid"])):
            self.assertAlmostEqual(res["average"][g], res["individual"][:, g].mean(), delta=1e-9)

    def test_o6_sklearn_top_input_agreement(self):
        """AC2: sklearn permutation_importance agrees on the top input in at least 90% of seeds."""
        agree = 0
        for seed in range(10):
            st = make_state(seed=seed)
            explain._CACHE.clear()
            ours = explain.importance_rank(explain.validation_importance(st, 5, seed)["importances"])[0]
            X = st["fit"]["imputer"].transform(st["frame"][st["fit"]["inputs"]].to_numpy(float)[st["split"]["validation"]])
            y = st["frame"]["C2y"].to_numpy(float)[st["split"]["validation"]]
            r = permutation_importance(st["model"], X, y, n_repeats=5, random_state=seed,
                                       scoring="neg_mean_absolute_error", n_jobs=1)
            theirs = st["fit"]["inputs"][int(np.argmax(r.importances_mean))]
            if ours == theirs:
                agree += 1
        self.assertGreaterEqual(agree, 9)

    def test_o7_informative_nonnegative(self):
        """AC2: importance of the informative input is non-negative on average."""
        st = make_state()
        explain._CACHE.clear()
        res = explain.validation_importance(st, 5, 0)
        self.assertGreaterEqual(res["importances"]["x1"]["mean"], 0.0)

    def test_o8_same_seed_reproducible(self):
        """AC2: the same seed reproduces identical results."""
        st = make_state()
        explain._CACHE.clear()
        a = explain.validation_importance(st, 4, 7)
        explain._CACHE.clear()
        b = explain.validation_importance(st, 4, 7)
        self.assertEqual(a["importances"], b["importances"])


if __name__ == "__main__":
    unittest.main()
