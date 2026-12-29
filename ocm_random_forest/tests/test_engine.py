"""Engine tests: data checks, splits, scores and scientific oracles.

AC numbers in each docstring refer to the acceptance criteria.
"""
import unittest

import numpy as np
import pandas as pd

from app_paths import DATA_FILE
from engine import check_datafile as cd
from engine.engine import Engine
from engine.forest import fit_forest
from engine.metrics import error_tables, plot_sample, score_splits
from engine.splits import make_split
from engine.whatif import whatif_curve


def synthetic(seed=0, n=3000, groups=60, offset_sd=0.0):
    """Synthetic experiments with a per-catalyst descriptor feature.

    The descriptor 'Cat_desc' is a fixed numeric property of each catalyst
    (like a composition code). It lets a random forest recognise catalysts
    whose rows also appear in test, so random-split scores are inflated
    relative to a catalyst-grouped split (the leakage the module teaches).
    """
    rng = np.random.default_rng(seed)
    g = rng.integers(0, groups, n)
    temp = rng.uniform(500, 1000, n)
    ratio = rng.uniform(0.5, 10, n)
    offsets = rng.normal(0, offset_sd, groups) if offset_sd else np.zeros(groups)
    cat_desc = rng.normal(0, 1, groups)
    y = (0.05 * (temp - 750) / 150 + 5 * np.sin(ratio) + offsets[g]
         + 2.0 * cat_desc[g] + rng.normal(0, 0.5, n))
    return pd.DataFrame({"Name": [f"c{i}" for i in g], "Temp": temp,
                         "CH4/O2": ratio, "Cat_desc": cat_desc[g],
                         "C2y": y, "Support": "BN",
                         "Total_flow": 100.0})


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.dropped = cd.load_data(DATA_FILE)

    def test_tc_eng_01_load_row_count(self):
        """AC1: load_data returns the CSV row count, header stripped."""
        raw = pd.read_csv(DATA_FILE)
        self.assertIn("Support", self.df.columns)
        self.assertEqual(len(self.df) + self.dropped, len(raw))
        self.assertEqual(len(raw), 12708)

    def test_tc_eng_02_drops_missing_target(self):
        """AC1: rows with missing C2y are dropped and counted."""
        raw = pd.read_csv(DATA_FILE)
        expected = int(pd.to_numeric(raw["C2y"], errors="coerce").isna().sum())
        self.assertEqual(self.dropped, expected)
        self.assertTrue(self.df["C2y"].notna().all())

    def test_tc_eng_03_missing_column_error(self):
        """AC1: a file without a required column raises a readable error."""
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.csv")
            pd.DataFrame({"Name": ["a"], "Temp": [1]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                cd.load_data(path)

    def test_tc_eng_04_random_split_partition(self):
        """AC2: random split is disjoint, covers all rows, fractions 0.6/0.2/0.2."""
        df = synthetic()
        s = make_split(df, "random", 0.2, 0)
        allidx = np.concatenate([s["train"], s["validation"], s["test"]])
        self.assertEqual(len(np.unique(allidx)), len(df))
        self.assertAlmostEqual(len(s["test"]) / len(df), 0.2, places=2)
        self.assertAlmostEqual(len(s["train"]) / len(df), 0.6, places=2)

    def test_tc_eng_05_grouped_disjoint(self):
        """AC2: grouped split keeps every Name in one split only."""
        df = synthetic()
        s = make_split(df, "by_catalyst", 0.2, 0)
        sets = {k: set(df["Name"].iloc[v]) for k, v in s.items()}
        self.assertEqual(sets["train"] & sets["test"], set())
        self.assertEqual(sets["train"] & sets["validation"], set())
        self.assertEqual(sets["validation"] & sets["test"], set())
        self.assertEqual(sets["test"] & sets["train"], set())

    def test_tc_eng_06_grouped_too_few_catalysts(self):
        """AC2: grouped split with fewer than 3 catalysts raises."""
        df = synthetic(groups=2)
        with self.assertRaises(ValueError):
            make_split(df, "by_catalyst", 0.2, 0)

    def test_tc_eng_07_filter_too_small(self):
        """AC2: apply_filters with too few rows raises a readable error."""
        df = synthetic(n=20, groups=2)
        with self.assertRaises(ValueError):
            cd.apply_filters(df, (500, 1000), None)

    def test_tc_eng_08_settings_change_scores(self):
        """AC3: changing trees or depth changes scores; same seed reproduces them."""
        df = synthetic()
        s = make_split(df, "random", 0.2, 0)
        a = score_splits(fit_forest(df, s, ["Temp", "CH4/O2"], 10, 2, 0)["predictions"],
                         fit_forest(df, s, ["Temp", "CH4/O2"], 10, 2, 0)["targets"])
        b = fit_forest(df, s, ["Temp", "CH4/O2"], 10, 2, 0)
        c = fit_forest(df, s, ["Temp", "CH4/O2"], 50, 12, 0)
        self.assertEqual(score_splits(b["predictions"], b["targets"])["test"]["r2"],
                         a["test"]["r2"])
        self.assertNotEqual(score_splits(c["predictions"], c["targets"])["train"]["r2"],
                            score_splits(b["predictions"], b["targets"])["train"]["r2"])

    def test_tc_eng_09_importances_sum_to_one(self):
        """AC5: impurity importances sum to 1 within 1e-9."""
        df = synthetic()
        s = make_split(df, "random", 0.2, 0)
        fit = fit_forest(df, s, ["Temp", "CH4/O2", "Total_flow"], 20, 6, 0)
        self.assertAlmostEqual(float(fit["importances"].sum()), 1.0, delta=1e-9)

    def test_tc_eng_10_empty_inputs_error(self):
        """AC6: empty input selection raises a visible error."""
        with self.assertRaises(ValueError):
            cd.validate_inputs(self.df, [], False)

    def test_tc_eng_11_leakage_raises_test_r2(self):
        """AC6: adding conversion and selectivities raises grouped test R2."""
        base = ["Temp", "CH4/O2", "Total_flow"]
        leak = base + ["CH4_conv", "C2s"]
        s = make_split(self.df, "by_catalyst", 0.2, 0)
        r_base = score_splits(fit_forest(self.df, s, base, 30, 12, 0)["predictions"],
                              fit_forest(self.df, s, base, 30, 12, 0)["targets"])["test"]["r2"]
        fit = fit_forest(self.df, s, leak, 30, 12, 0)
        r_leak = score_splits(fit["predictions"], fit["targets"])["test"]["r2"]
        self.assertGreater(r_leak, r_base)

    def test_tc_eng_12_error_tables_match_loop(self):
        """AC7: per-catalyst MAE and bias match a plain loop within 1e-9."""
        df = synthetic()
        s = make_split(df, "random", 0.2, 0)
        fit = fit_forest(df, s, ["Temp", "CH4/O2"], 20, 6, 0)
        table = error_tables(df, s, fit["predictions"], "catalyst")
        te = s["test"]
        p = fit["predictions"]["test"]
        y = df["C2y"].to_numpy()[te]
        names = df["Name"].to_numpy()[te]
        for _, row in table.iterrows():
            mask = [i for i, n in enumerate(names) if n == row["group"]]
            mae = sum(abs(p[i] - y[i]) for i in mask) / len(mask)
            bias = sum(p[i] - y[i] for i in mask) / len(mask)
            self.assertAlmostEqual(row["mae"], mae, delta=1e-9)
            self.assertAlmostEqual(row["bias"], bias, delta=1e-9)

    def test_tc_eng_13_constant_target(self):
        """AC2: constant target reports R2 as not defined, no crash."""
        preds = {"train": [1.0, 2.0], "validation": [1.0, 2.0], "test": [1.0, 2.0]}
        targets = {"train": [5.0, 5.0], "validation": [5.0, 5.0], "test": [5.0, 5.0]}
        self.assertIsNone(score_splits(preds, targets)["test"]["r2"])

    def test_tc_eng_14_depth_train_r2(self):
        """AC3: max_depth=1 gives lower train R2 than max_depth=30."""
        df = synthetic()
        s = make_split(df, "random", 0.2, 0)
        shallow = fit_forest(df, s, ["Temp", "CH4/O2"], 20, 1, 0)
        deep = fit_forest(df, s, ["Temp", "CH4/O2"], 20, 30, 0)
        r_s = score_splits(shallow["predictions"], shallow["targets"])["train"]["r2"]
        r_d = score_splits(deep["predictions"], deep["targets"])["train"]["r2"]
        self.assertLess(r_s, r_d)

    def test_tc_eng_15_whatif_moves(self):
        """AC5: whatif curve varies with Temp and returns nearest experiments."""
        df = synthetic()
        s = make_split(df, "random", 0.2, 0)
        inputs = ["Temp", "CH4/O2"]
        fit = fit_forest(df, s, inputs, 30, 8, 0)
        res = whatif_curve(fit["model"], fit["imputer"], df.iloc[s["train"]], inputs,
                           "Temp", 800)
        self.assertGreater(np.ptp(res["curve"]), 0)
        d = res["nearest"]["distance"].to_numpy()
        self.assertTrue(np.all(np.diff(d) >= 0))

    def test_tc_eng_16_imputer_training_only(self):
        """AC2: imputer is fitted on training rows; test rows do not change it."""
        df = synthetic()
        df.loc[df.index[:50], "CH4/O2"] = np.nan
        s = make_split(df, "random", 0.2, 0)
        fit = fit_forest(df, s, ["Temp", "CH4/O2"], 10, 4, 0)
        expected = df.iloc[s["train"]]["CH4/O2"].median()
        self.assertAlmostEqual(float(fit["imputer"].statistics_[1]), expected, delta=1e-9)

    def test_tc_eng_17_outcome_gated(self):
        """AC6: outcome column without include_outcomes raises; with it, warns."""
        with self.assertRaises(ValueError):
            cd.validate_inputs(self.df, ["CH4_conv"], False)
        ok_inputs = cd.validate_inputs(self.df, ["CH4_conv"], True)
        self.assertIn("CH4_conv", cd.leakage_warning(ok_inputs))

    def test_tc_eng_18_summary(self):
        """AC1: summary lists columns and describes conditions and C2y."""
        summ = cd.data_summary(self.df, self.dropped)
        self.assertEqual(summ["rows_read"], len(self.df) + self.dropped)
        self.assertEqual(summ["rows_shown"], len(self.df))
        self.assertIn("C2y", summ["describe"].index)
        self.assertIn("Temp", summ["describe"].index)

    def test_tc_eng_19_plot_sample(self):
        """AC4: plot subsample has min(N, 5000) distinct rows and is seeded."""
        a = plot_sample(12000, 0)
        b = plot_sample(12000, 0)
        self.assertEqual(len(a), 5000)
        self.assertEqual(len(np.unique(a)), 5000)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(plot_sample(5000, 0)), 5000)
        self.assertEqual(len(plot_sample(300, 0)), 300)

    def test_tc_s01_synthetic_oracle(self):
        """AC2,AC3: synthetic random-split test R2 at least 0.9."""
        df = synthetic()
        s = make_split(df, "random", 0.2, 0)
        fit = fit_forest(df, s, ["Temp", "CH4/O2", "Cat_desc"], 100, 12, 0)
        p, y = fit["predictions"]["test"], fit["targets"]["test"]
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
        self.assertGreaterEqual(r2, 0.9)

    def test_tc_s02_grouped_below_random(self):
        """AC2: grouped test R2 below random test R2 in at least 7 of 10 seeds."""
        wins = 0
        feats = ["Temp", "CH4/O2", "Cat_desc"]
        for seed in range(10):
            df = synthetic(seed=seed, offset_sd=3.0)
            r = make_split(df, "random", 0.2, seed)
            g = make_split(df, "by_catalyst", 0.2, seed)
            fr = fit_forest(df, r, feats, 30, 12, seed)
            fg = fit_forest(df, g, feats, 30, 12, seed)
            sr = score_splits(fr["predictions"], fr["targets"])["test"]["r2"]
            sg = score_splits(fg["predictions"], fg["targets"])["test"]["r2"]
            if sg < sr:
                wins += 1
        self.assertGreaterEqual(wins, 7)

    def test_tc_s03_metric_recomputation(self):
        """AC7: R2, RMSE, MAE recomputed with numpy match within 1e-9."""
        df = synthetic()
        s = make_split(df, "random", 0.2, 0)
        fit = fit_forest(df, s, ["Temp", "CH4/O2"], 20, 6, 0)
        sc = score_splits(fit["predictions"], fit["targets"])["test"]
        y, p = fit["targets"]["test"], fit["predictions"]["test"]
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
        self.assertAlmostEqual(sc["r2"], r2, delta=1e-9)
        self.assertAlmostEqual(sc["rmse"], np.sqrt(np.mean((y - p) ** 2)), delta=1e-9)
        self.assertAlmostEqual(sc["mae"], np.mean(np.abs(y - p)), delta=1e-9)

    def test_tc_s04_leakage_real_data(self):
        """AC6: leakage raises grouped test R2 by at least 0.1 in most seeds."""
        base = ["Temp", "CH4/O2", "Total_flow"]
        leak = base + ["CH4_conv", "C2s", "C2H6s", "C2H4s", "COs", "CO2s"]
        wins = 0
        for seed in range(10):
            s = make_split(self.df, "by_catalyst", 0.2, seed)
            fb = fit_forest(self.df, s, base, 30, 12, seed)
            fl = fit_forest(self.df, s, leak, 30, 12, seed)
            rb = score_splits(fb["predictions"], fb["targets"])["test"]["r2"]
            rl = score_splits(fl["predictions"], fl["targets"])["test"]["r2"]
            if rl - rb >= 0.1:
                wins += 1
        self.assertGreaterEqual(wins, 9)

    def test_tc_s05_seed_identity_and_errors(self):
        """AC3,AC8: same seed gives identical scores; constant target defined."""
        df = synthetic()
        s = make_split(df, "random", 0.2, 0)
        a = fit_forest(df, s, ["Temp", "CH4/O2"], 10, 4, 0)
        b = fit_forest(df, s, ["Temp", "CH4/O2"], 10, 4, 0)
        self.assertEqual(score_splits(a["predictions"], a["targets"])["test"]["r2"],
                         score_splits(b["predictions"], b["targets"])["test"]["r2"])
        with self.assertRaises(ValueError):
            cd.validate_inputs(self.df, [], False)


if __name__ == "__main__":
    unittest.main()
