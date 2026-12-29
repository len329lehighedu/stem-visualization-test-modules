"""Engine tests: split, determinism, reference check, validation and cleaning."""
import os
import sys
import unittest

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app_paths import DATA_FILE  # noqa: E402
from engine.data_io import load_dataset, filter_explore  # noqa: E402
from engine.features import DEFAULT_FEATURES, OPERATING_FEATURES, validate_selection  # noqa: E402
from engine.splitting import grouped_split  # noqa: E402
from engine.regression import train_regressor  # noqa: E402
from engine.classification import train_classifier, label_high_c2  # noqa: E402

_CACHE = {}


def _frame():
    if "f" not in _CACHE:
        _CACHE["f"], _CACHE["dropped"] = load_dataset(DATA_FILE)
    return _CACHE["f"], _CACHE["dropped"]


class TestEngine(unittest.TestCase):

    def test_grouped_split_no_shared_catalyst(self):
        frame, _ = _frame()
        split = grouped_split(frame, DEFAULT_FEATURES, "C2y", 0.2, 42, "by_catalyst")
        self.assertEqual(len(split["train_names"] & split["test_names"]), 0)

    def test_same_seed_identical_metrics(self):
        frame, _ = _frame()
        a = train_regressor(frame, "C2y", DEFAULT_FEATURES, "random_forest", 42, 0.2)
        b = train_regressor(frame, "C2y", DEFAULT_FEATURES, "random_forest", 42, 0.2)
        self.assertEqual(a.r2_test, b.r2_test)
        self.assertEqual(a.rmse_test, b.rmse_test)

    def test_ac1_reference_matches_direct_sklearn(self):
        frame, _ = _frame()
        res = train_regressor(frame, "C2y", DEFAULT_FEATURES, "random_forest", 42, 0.2)
        splitter = ShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr, te = next(splitter.split(frame))
        rf = RandomForestRegressor(n_estimators=200, n_jobs=1, random_state=42)
        rf.fit(frame.iloc[tr][DEFAULT_FEATURES].values, frame.iloc[tr]["C2y"].values)
        pred = rf.predict(frame.iloc[te][DEFAULT_FEATURES].values)
        y = frame.iloc[te]["C2y"].values
        r2_ref = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        self.assertLess(abs(res.r2_test - r2_ref), 1e-9)

    def test_ac1_random_forest_r2_above_half(self):
        frame, _ = _frame()
        res = train_regressor(frame, "C2y", DEFAULT_FEATURES, "random_forest", 42, 0.2,
                              "random")
        self.assertGreater(res.r2_test, 0.5)

    def test_by_catalyst_lower_r2_than_random(self):
        frame, _ = _frame()
        rand = train_regressor(frame, "C2y", DEFAULT_FEATURES, "random_forest", 42, 0.2,
                               "random")
        grp = train_regressor(frame, "C2y", DEFAULT_FEATURES, "random_forest", 42, 0.2,
                              "by_catalyst")
        self.assertLess(grp.r2_test, rand.r2_test)

    def test_one_class_threshold_raises(self):
        frame, _ = _frame()
        with self.assertRaises(ValueError):
            train_classifier(frame, OPERATING_FEATURES, 1000.0, "logistic_regression",
                             "rbf", 1.0, 42, 0.2)

    def test_validation_rejects_bad_selection(self):
        with self.assertRaises(ValueError):
            validate_selection("C2y", [])
        with self.assertRaises(ValueError):
            validate_selection("C2y", ["C2y", "Temp"])
        with self.assertRaises(ValueError):
            validate_selection("C2y", ["Temp", "CH4_conv"])
        many = ["M1_mol_percentage", "M2_mol_percentage", "M3_mol_percentage", "M2_mol",
                "M3_mol", "M1_atom_number", "M2_atom_number", "M3_atom_number",
                "Support_ID", "Temp", "CT"]
        with self.assertRaises(ValueError):
            validate_selection("C2y", many, "poly3")

    def test_nan_rows_dropped_and_counted(self):
        frame, dropped = _frame()
        self.assertGreaterEqual(dropped, 0)
        self.assertFalse(frame[OPERATING_FEATURES + ["C2y"]].isna().any().any())

    def test_empty_explore_filter_raises(self):
        frame, _ = _frame()
        with self.assertRaises(ValueError):
            filter_explore(frame, 1e9, 0, 2000)

    def test_label_high_c2(self):
        self.assertEqual(list(label_high_c2([10, 15, 20], 15)), [0, 1, 1])


if __name__ == "__main__":
    unittest.main()
