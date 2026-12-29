"""Engine tests for the depth sweep (AC2, AC3, AC4, AC5, AC6).

Sweeps are computed once in setUpClass and shared, so the 180 s test budget holds.
"""
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from app_paths import DATA_FILE
from engine import check_datafile as cd
from engine.overfit import (DEPTHS, best_depth, cached_sweep, depth_sweep,
                            gap_start, scatter_at_depth)
from engine.splits import make_split


def synthetic(seed=0, n=600):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-1, 1, n)
    x2 = rng.uniform(-1, 1, n)
    y = np.sin(3 * x1) + 0.5 * x2 + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "C2y": y, "Name": [f"g{i % 30}" for i in range(n)]})
    df.attrs["inputs"] = ["x1", "x2"]
    return df


def direct_mae(df, split, inputs, depth, n_trees, seed):
    """Refit with sklearn and numpy, independent of the sweep code."""
    X = df[inputs].to_numpy(float)
    y = df["C2y"].to_numpy(float)
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    Xtr = imp.fit_transform(X[split["train"]])
    model = RandomForestRegressor(n_estimators=n_trees,
                                  max_depth=depth if depth is not None else None,
                                  min_samples_leaf=1, max_features=1.0,
                                  random_state=seed, n_jobs=-1)
    model.fit(Xtr, y[split["train"]])
    tr = np.abs(model.predict(imp.transform(X[split["train"]])) - y[split["train"]]).mean()
    va = np.abs(model.predict(imp.transform(X[split["validation"]])) - y[split["validation"]]).mean()
    return float(tr), float(va)


class TestOverfitEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real, _ = cd.load_data(DATA_FILE)
        cls.real.attrs["inputs"] = ["Temp", "CH4/O2", "Total_flow"]
        cls.syn = synthetic()
        # Shared results: one sweep per (data, trees, split, seed) for the whole class.
        cls.real_sweep = depth_sweep(cls.real, 10, "random", 0)
        cls.syn_sweep = depth_sweep(cls.syn, 20, "random", 0)

    def test_t_eng_01_sweep_shape(self):
        """AC2,AC6: depth grid 1..20 plus None; arrays of equal length."""
        sw = self.real_sweep
        self.assertEqual(sw["depths"], list(range(1, 21)) + [None])
        self.assertEqual(len(sw["train_mae"]), len(sw["depths"]))
        self.assertEqual(len(sw["val_mae"]), len(sw["depths"]))

    def test_t_eng_02_direct_recompute(self):
        """AC6: plotted MAE equals direct sklearn recomputation within 1e-9."""
        sw = self.real_sweep
        split = make_split(self.real, "random", 0.2, 0)
        for depth in (1, 5, None):
            i = sw["depths"].index(depth)
            tr, va = direct_mae(self.real, split, self.real.attrs["inputs"], depth, 10, 0)
            self.assertAlmostEqual(sw["train_mae"][i], tr, delta=1e-9)
            self.assertAlmostEqual(sw["val_mae"][i], va, delta=1e-9)

    def test_t_eng_03_synthetic_depth1(self):
        """AC6: synthetic random split, validation MAE at depth 1 above training MAE."""
        sw = depth_sweep(self.syn, 100, "random", 0)
        self.assertGreater(sw["val_mae"][0], sw["train_mae"][0])

    def test_t_eng_04_unlimited_memorises(self):
        """AC6: training MAE at unlimited depth at most 60% of validation MAE, in 7 of 10 seeds."""
        ok = 0
        for seed in range(10):
            df = synthetic(seed=seed)
            df.attrs["inputs"] = ["x1", "x2"]
            sw = depth_sweep(df, 100, "random", seed)
            if sw["train_mae"][-1] <= 0.6 * sw["val_mae"][-1]:
                ok += 1
        self.assertGreaterEqual(ok, 7)

    def test_t_eng_05_best_depth_and_gap(self):
        """AC2,AC3: best depth is argmin of validation MAE, ties to shallower; gap start rule."""
        depths = [1, 2, 3, None]
        self.assertEqual(best_depth(depths, [0.5, 0.3, 0.3, 0.4]), 2)
        val = np.array([0.5, 0.4, 0.45, 0.6])
        tr = np.array([0.5, 0.2, 0.1, 0.05])
        # gap at depth 1 is 0; at depth 2 it is 0.2 > 0.04, so gap starts at 2
        self.assertEqual(gap_start(depths, tr, val), 2)
        self.assertIsNone(gap_start([1, 2], [0.5, 0.5], [0.5, 0.5]))
        sw = self.syn_sweep
        self.assertEqual(sw["best_depth"], sw["depths"][int(np.argmin(sw["val_mae"]))])

    def test_t_eng_06_grouped_above_random(self):
        """AC4: on grouped synthetic data, grouped validation MAE above random at same depth."""
        df = synthetic(seed=3)
        rng = np.random.default_rng(3)
        offsets = rng.normal(0, 0.5, 30)
        df["C2y"] = df["C2y"] + offsets[np.arange(len(df)) % 30]
        r = depth_sweep(df, 50, "random", 0)
        g = depth_sweep(df, 50, "catalyst_grouped", 0)
        i = r["depths"].index(12)
        self.assertGreater(g["val_mae"][i], r["val_mae"][i])

    def test_t_eng_07_reproducible(self):
        """AC6: same seed gives the same sweep (to 1e-12, the float order of tree averaging); another seed changes validation MAE."""
        a = self.syn_sweep
        b = depth_sweep(self.syn, 20, "random", 0)
        c = depth_sweep(self.syn, 20, "random", 1)
        np.testing.assert_allclose(a["val_mae"], b["val_mae"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a["train_mae"], b["train_mae"], rtol=0, atol=1e-12)
        self.assertFalse(np.allclose(a["val_mae"], c["val_mae"], rtol=0, atol=1e-12))

    def test_t_eng_08_five_trees(self):
        """AC1: n_trees=5 runs and gives finite MAE on the full depth grid."""
        sw = depth_sweep(self.syn, 5, "random", 0)
        self.assertEqual(len(sw["depths"]), len(DEPTHS))
        self.assertTrue(np.all(np.isfinite(sw["val_mae"])))

    def test_t_eng_09_scatter_at_depth(self):
        """AC5: scatter arrays are aligned and capped at 5000 points."""
        s = scatter_at_depth(self.syn_sweep, 5)
        for part in ("training", "validation"):
            self.assertEqual(len(s[part]["measured"]), len(s[part]["predicted"]))
            self.assertLessEqual(len(s[part]["measured"]), 5000)

    def test_t_eng_10_cache_computes_once(self):
        """AC1,AC4: cached_sweep computes once per key."""
        storage, calls = {}, []

        def compute():
            calls.append(1)
            return {"v": len(calls)}

        cached_sweep(storage, ("random", 100, 0), compute)
        cached_sweep(storage, ("random", 100, 0), compute)
        self.assertEqual(len(calls), 1)
        cached_sweep(storage, ("random", 50, 0), compute)
        cached_sweep(storage, ("catalyst_grouped", 100, 0), compute)
        self.assertEqual(len(calls), 3)

    def test_t_eng_11_test_rows_unused(self):
        """AC2: depth sweep never reads the test part (shuffled test labels leave MAE unchanged, to 1e-12)."""
        split = make_split(self.syn, "random", 0.2, 0)
        spoiled = self.syn.copy()
        spoiled.loc[spoiled.index[split["test"]], "C2y"] = 1e6
        sw2 = depth_sweep(spoiled, 20, "random", 0)
        np.testing.assert_allclose(self.syn_sweep["val_mae"], sw2["val_mae"], rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
