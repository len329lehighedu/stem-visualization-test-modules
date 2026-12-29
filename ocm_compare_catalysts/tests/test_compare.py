"""Engine oracle tests for the catalyst comparison."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app_paths import DATA_FILE  # noqa: E402
from engine.data_io import load_dataset  # noqa: E402
from engine.compare import (catalyst_options, validate_pair, compare_pair,  # noqa: E402
                            range_warnings)


def _synthetic():
    """Seed 0 synthetic frame: A has 6 rows, B has 3 rows; ranges disjoint."""
    rng = np.random.RandomState(0)
    a_temp = np.linspace(700, 800, 6)
    b_temp = np.linspace(850, 900, 3)
    rows = []
    for t, y in zip(a_temp, [1, 2, 3, 4, 5, 6]):
        rows.append({"Name": "A", "Temp": t, "C2y": float(y), "CH4_conv": 10 + rng.rand(),
                     "CT": 5.0, "Total_flow": 100.0, "Ar_flow": 10.0, "CH4_flow": 40.0,
                     "O2_flow": 20.0, "CH4/O2": 2.0})
    for t, y in zip(b_temp, [10, 12, 14]):
        rows.append({"Name": "B", "Temp": t, "C2y": float(y), "CH4_conv": 10 + rng.rand(),
                     "CT": 5.0, "Total_flow": 100.0, "Ar_flow": 10.0, "CH4_flow": 40.0,
                     "O2_flow": 20.0, "CH4/O2": 2.0})
    return pd.DataFrame(rows)


_CACHE = {}


def _real():
    if "f" not in _CACHE:
        _CACHE["f"], _ = load_dataset(DATA_FILE)
    return _CACHE["f"]


class TestCompare(unittest.TestCase):

    def test_t1_synthetic_stats(self):
        """AC3: synthetic stats match hand values within 1e-9."""
        df = _synthetic()
        res = compare_pair(df, "A", "B", "C2y", "Temp")
        sa, sb = res["stats"]["A"], res["stats"]["B"]
        self.assertEqual(sa["n"], 6)
        self.assertEqual(sb["n"], 3)
        self.assertAlmostEqual(sa["best_c2"], 6.0, delta=1e-9)
        self.assertAlmostEqual(sb["best_c2"], 14.0, delta=1e-9)
        self.assertAlmostEqual(sa["mean_c2"], 3.5, delta=1e-9)
        self.assertAlmostEqual(sb["mean_c2"], 12.0, delta=1e-9)
        self.assertAlmostEqual(sa["temp_min"], 700.0, delta=1e-9)
        self.assertAlmostEqual(sa["temp_max"], 800.0, delta=1e-9)
        self.assertAlmostEqual(sb["temp_min"], 850.0, delta=1e-9)
        self.assertAlmostEqual(sb["temp_max"], 900.0, delta=1e-9)

    def test_t2_synthetic_warnings(self):
        """AC4: different-ranges and few-experiments warnings appear."""
        df = _synthetic()
        warnings = range_warnings(df, "A", "B", "Temp")
        self.assertTrue(any("different ranges" in w for w in warnings))
        self.assertTrue(any("Catalyst B has only 3" in w for w in warnings))

    def test_t3_real_five_catalysts_all_pairs(self):
        """AC3: real data, five largest catalysts, all 10 pairs, plain pandas oracle."""
        df = _real()
        top = df["Name"].value_counts().index[:5].tolist()
        grouped = df.groupby("Name")
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a, b = top[i], top[j]
                res = compare_pair(df, a, b, "C2y", "Temp")
                for label, name in (("A", a), ("B", b)):
                    g = grouped.get_group(name)
                    s = res["stats"][label]
                    self.assertEqual(s["n"], int(len(g)))
                    self.assertAlmostEqual(s["best_c2"], float(g["C2y"].max()), delta=1e-9)
                    self.assertAlmostEqual(s["mean_c2"], float(g["C2y"].mean()), delta=1e-9)
                    self.assertAlmostEqual(s["temp_min"], float(g["Temp"].min()), delta=1e-9)
                    self.assertAlmostEqual(s["temp_max"], float(g["Temp"].max()), delta=1e-9)

    def test_t4_identical_ranges_no_warning(self):
        """AC4: identical ranges and at least 5 rows each give no warnings."""
        rows = []
        for name in ("P", "Q"):
            for k in range(6):
                rows.append({"Name": name, "Temp": 700.0 + 20 * k, "C2y": 5.0 + k,
                             "CH4_conv": 30.0 + k, "CT": 5.0, "Total_flow": 100.0,
                             "Ar_flow": 10.0, "CH4_flow": 40.0, "O2_flow": 20.0,
                             "CH4/O2": 2.0})
        df = pd.DataFrame(rows)
        self.assertEqual(range_warnings(df, "P", "Q", "Temp"), [])

    def test_t5_validate_pair_messages(self):
        """AC5: same, empty and unknown picks give messages; valid picks give None."""
        names = ["A", "B"]
        self.assertIsNotNone(validate_pair("A", "A", names))
        self.assertIsNotNone(validate_pair("", "B", names))
        self.assertIsNotNone(validate_pair("A", "Z", names))
        self.assertIsNone(validate_pair("A", "B", names))

    def test_t6_compare_does_not_modify_frame_and_no_nan(self):
        """Edge: input frame unchanged; returned values are plain floats/ints, no NaN."""
        df = _synthetic()
        before = df.copy()
        res = compare_pair(df, "A", "B", "C2y", "Temp")
        pd.testing.assert_frame_equal(df, before)
        self.assertIsInstance(res["stats"]["A"]["n"], int)
        self.assertIsInstance(res["stats"]["A"]["best_c2"], float)
        for label in ("A", "B"):
            for v in res["overlay"][label]["x"] + res["overlay"][label]["y"]:
                self.assertFalse(np.isnan(v))

    def test_t7_catalyst_options_sorted_unique_non_empty(self):
        """AC1: options sorted, unique, excluding NaN and empty strings."""
        df = pd.DataFrame({"Name": ["B", "A", "", None, "B", "C"]})
        self.assertEqual(catalyst_options(df), ["A", "B", "C"])

    def test_t_eng_01_synthetic_stats_again(self):
        """AC3: synthetic stats (copy of T1 under the feature-name convention)."""
        self.test_t1_synthetic_stats()

    def test_t_eng_02_synthetic_warnings_again(self):
        """AC4: synthetic warnings (copy of T2)."""
        self.test_t2_synthetic_warnings()

    def test_t_eng_03_real_pairs_again(self):
        """AC3: real five-catalyst pairs (copy of T3)."""
        self.test_t3_real_five_catalysts_all_pairs()

    def test_t_eng_04_identical_ranges_again(self):
        """AC4: identical ranges (copy of T4)."""
        self.test_t4_identical_ranges_no_warning()

    def test_t_eng_05_validation_again(self):
        """AC5: validation messages (copy of T5)."""
        self.test_t5_validate_pair_messages()

    def test_t_eng_06_no_mutation_again(self):
        """AC3: no mutation and plain types (copy of T6)."""
        self.test_t6_compare_does_not_modify_frame_and_no_nan()

    def test_t_eng_07_options_again(self):
        """AC1: options (copy of T7)."""
        self.test_t7_catalyst_options_sorted_unique_non_empty()


if __name__ == "__main__":
    unittest.main()
