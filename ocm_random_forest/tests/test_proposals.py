"""Engine tests for the Next experiment proposals (AC1, AC2, AC4, AC6, AC7)."""
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from engine import proposals as pr


def synthetic(seed=0, n=600):
    """Three catalysts, smooth surface, one catalyst with an empty high-temperature corner."""
    rng = np.random.default_rng(seed)
    names = rng.choice(["A", "B", "C"], n)
    temp = rng.uniform(500, 1000, n)
    ratio = rng.uniform(0.5, 10, n)
    ct = rng.uniform(0.5, 3, n)
    empty = (names == "C") & (temp > 850) & (ratio > 5)
    temp = np.where(empty, rng.uniform(500, 800, n), temp)
    offset = {"A": 0.0, "B": 4.0, "C": -3.0}
    y = (np.array([offset[c] for c in names]) + 40 * np.exp(-((temp - 800) / 200) ** 2)
         * (1 + np.sin(ratio) / 3) + 2 * ct + rng.normal(0, 0.5, n))
    return pd.DataFrame({"Name": names, "Temp": temp, "CH4/O2": ratio, "CT": ct,
                         "C2y": y, "Total_flow": 100.0})


INPUTS = ["Temp", "CH4/O2", "CT", "Total_flow"]


def fit(df, seed=0):
    imp = SimpleImputer(strategy="median").fit(df[INPUTS].to_numpy(float))
    model = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=seed,
                                  n_jobs=1).fit(imp.transform(df[INPUTS].to_numpy(float)),
                                                df["C2y"].to_numpy(float))
    return model, imp


class TestProposals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic()
        cls.model, cls.imp = fit(cls.df)
        cls.info = pr.build_candidates(cls.df, "A", 0, INPUTS)
        cls.scored = pr.score_candidates(cls.model, cls.imp, cls.info["candidates"])

    def test_t1_candidates_exclude_measured(self):
        """AC1: no candidate row equals a measured row of the catalyst after rounding."""
        rows = self.df[self.df["Name"] == "A"][INPUTS].to_numpy(float)
        keys = {tuple(float(f"{v:.6g}") for v in r) for r in rows}
        for r in self.info["candidates"][INPUTS].to_numpy(float):
            self.assertNotIn(tuple(float(f"{v:.6g}") for v in r), keys)

    def test_t2_five_proposals_distinct_from_measured(self):
        """AC1: each list has exactly 5 entries, none equal to a measured row."""
        res = pr.rank_proposals(self.scored, 0.5, self.info)
        measured = self.info["measured"]
        for key in ("exploit", "explore", "blended"):
            entries = res[key]["entries"]
            self.assertEqual(len(entries), 5)
            for e in entries:
                vals = np.array([e[v] for v in self.info["varied"]])
                self.assertFalse(np.any(np.all(np.isclose(measured, vals, atol=1e-9), axis=1)))

    def test_t3_values_within_observed_range(self):
        """AC2: varied values lie within the catalyst's observed min and max."""
        res = pr.rank_proposals(self.scored, 0.5, self.info)
        for key in ("exploit", "explore", "blended"):
            for e in res[key]["entries"]:
                for v in self.info["varied"]:
                    lo, hi = self.info["ranges"][v]
                    self.assertGreaterEqual(e[v], lo - 1e-9)
                    self.assertLessEqual(e[v], hi + 1e-9)

    def test_t4_blend_extremes_match_pure_lists(self):
        """AC4: weight 0 equals exploit and weight 1 equals explore, as sets; weights differ."""
        def idx(res, key):
            return {e["index"] for e in res[key]["entries"]}
        r0 = pr.rank_proposals(self.scored, 0.0, self.info)
        r1 = pr.rank_proposals(self.scored, 1.0, self.info)
        rh = pr.rank_proposals(self.scored, 0.5, self.info)
        self.assertEqual(idx(r0, "blended"), idx(r0, "exploit"))
        self.assertEqual(idx(r1, "blended"), idx(r1, "explore"))
        self.assertFalse(idx(r0, "blended") == idx(r1, "blended") == idx(rh, "blended"))

    def test_t5_explore_sigma_exceeds_exploit(self):
        """AC3,AC4: explore proposals have higher mean sigma; exploit higher mean mu."""
        res = pr.rank_proposals(self.scored, 0.5, self.info)
        ex = res["exploit"]["entries"]
        xp = res["explore"]["entries"]
        self.assertGreater(np.mean([e["sigma"] for e in xp]), np.mean([e["sigma"] for e in ex]))
        self.assertGreater(np.mean([e["mu"] for e in ex]), np.mean([e["mu"] for e in xp]))

    def test_t6_scores_match_plain_loop(self):
        """AC3: vectorised mu and sigma equal a plain loop over estimators_."""
        X = self.imp.transform(self.info["candidates"][INPUTS].to_numpy(float))[:50]
        mu_loop, sig_loop = [], []
        for i in range(len(X)):
            vals = [t.predict(X[i:i + 1])[0] for t in self.model.estimators_]
            mu_loop.append(np.mean(vals))
            sig_loop.append(np.std(vals))
        sub = pr.score_candidates(self.model, self.imp, self.info["candidates"].iloc[:50])
        np.testing.assert_allclose(sub["mu"], mu_loop, atol=1e-9)
        np.testing.assert_allclose(sub["sigma"], sig_loop, atol=1e-9)
        self.assertTrue(np.all(np.isfinite(sub.to_numpy())))

    def test_t7_reveal_reports_both_groups(self):
        """AC6: reveal gives both group MAEs, correlation and far-row share."""
        train = self.df.iloc[:400].reset_index(drop=True)
        test = self.df.iloc[400:].reset_index(drop=True)
        res = pr.uncertainty_reveal(self.model, self.imp, test, train, INPUTS)
        self.assertIn("mae_high_sigma", res)
        self.assertIn("mae_low_sigma", res)
        self.assertIn("correlation", res)
        self.assertIn("far_share_above_low_mae", res)

    def test_t8_determinism_same_seed(self):
        """AC1,AC4: identical seed gives identical pools and proposals."""
        a = pr.build_candidates(self.df, "A", 0, INPUTS)
        b = pr.build_candidates(self.df, "A", 0, INPUTS)
        pd.testing.assert_frame_equal(a["candidates"], b["candidates"])
        sa = pr.score_candidates(self.model, self.imp, a["candidates"])
        sb = pr.score_candidates(self.model, self.imp, b["candidates"])
        ra = pr.rank_proposals(sa, 0.3, a)
        rb = pr.rank_proposals(sb, 0.3, b)
        self.assertEqual([e["index"] for e in ra["blended"]["entries"]],
                         [e["index"] for e in rb["blended"]["entries"]])

    def test_t9_edge_under_three_rows(self):
        """AC7: a catalyst with under 3 rows raises a readable ValueError."""
        tiny = self.df.iloc[:2].copy()
        tiny["Name"] = "Z"
        with self.assertRaises(ValueError):
            pr.build_candidates(tiny, "Z", 0, INPUTS)

    def test_t10_edge_zero_range(self):
        """AC7: a catalyst with zero range in every varied variable raises a message."""
        flat = self.df[self.df["Name"] == "A"].head(5).copy()
        flat["Temp"] = 800.0
        flat["CH4/O2"] = 2.0
        flat["CT"] = 1.0
        flat["Name"] = "F"
        with self.assertRaises(ValueError):
            pr.build_candidates(flat, "F", 0, INPUTS)

    def test_t11_edge_constant_sigma_scaling(self):
        """AC4,AC7: zero-range scaling returns zeros and blended still gives 5 entries."""
        const = pd.DataFrame({"mu": np.ones(len(self.scored)), "sigma": np.zeros(len(self.scored))})
        res = pr.rank_proposals(const, 0.5, self.info)
        self.assertEqual(len(res["blended"]["entries"]), 5)
        np.testing.assert_array_equal(pr._scale(np.zeros(4)), np.zeros(4))

    def test_t12_edge_reveal_few_test_rows(self):
        """AC6,AC7: fewer than 5 test rows returns a message and no numbers."""
        train = self.df.iloc[:400].reset_index(drop=True)
        test = self.df.iloc[400:402].reset_index(drop=True)
        res = pr.uncertainty_reveal(self.model, self.imp, test, train, INPUTS)
        self.assertIn("message", res)
        self.assertNotIn("mae_high_sigma", res)

    def test_t13_edge_catalyst_absent_from_training(self):
        """AC6,AC7: a catalyst absent from training gives a message for the reveal."""
        train = self.df[self.df["Name"] != "B"].reset_index(drop=True)
        test = self.df[self.df["Name"] == "B"].reset_index(drop=True)
        res = pr.uncertainty_reveal(self.model, self.imp, test, train, INPUTS, "B")
        self.assertIn("message", res)

    def test_t14_edge_unknown_catalyst(self):
        """AC7: an unknown or empty catalyst raises ValueError, no other exception."""
        with self.assertRaises(ValueError):
            pr.build_candidates(self.df, "nope", 0, INPUTS)
        with self.assertRaises(ValueError):
            pr.build_candidates(self.df, "", 0, INPUTS)

    def test_t15_no_refit_of_forest(self):
        """AC8: scoring does not change the forest's predictions on existing rows."""
        before = self.model.predict(self.imp.transform(self.df[INPUTS].to_numpy(float)))
        pr.score_candidates(self.model, self.imp, self.info["candidates"])
        after = self.model.predict(self.imp.transform(self.df[INPUTS].to_numpy(float)))
        np.testing.assert_array_equal(before, after)

    def test_t25_mean_distance_per_list(self):
        """AC5: mean distance per list equals a plain loop over measured rows."""
        res = pr.rank_proposals(self.scored, 0.5, self.info)
        measured = self.info["measured"]
        scale = np.array([self.info["ranges"][v][1] - self.info["ranges"][v][0]
                          for v in self.info["varied"]])
        for key in ("exploit", "explore", "blended"):
            dists = []
            for e in res[key]["entries"]:
                p = np.array([e[v] for v in self.info["varied"]])
                d = min(np.sqrt(np.sum(((p - m) / scale) ** 2)) for m in measured)
                dists.append(d)
            self.assertAlmostEqual(res[key]["mean_distance"], float(np.mean(dists)), delta=1e-9)
            self.assertTrue(np.isfinite(res[key]["mean_distance"]))

    def test_t27_proposals_deduplicated(self):
        """AC1: no two proposals in one list are within 1% of range on every variable."""
        res = pr.rank_proposals(self.scored, 0.5, self.info)
        spans = np.array([self.info["ranges"][v][1] - self.info["ranges"][v][0]
                          for v in self.info["varied"]])
        for key in ("exploit", "explore", "blended"):
            pts = np.array([[e[v] for v in self.info["varied"]] for e in res[key]["entries"]])
            for i in range(len(pts)):
                for j in range(i):
                    self.assertFalse(np.all(np.abs(pts[i] - pts[j]) < 0.01 * spans))


if __name__ == "__main__":
    unittest.main()
