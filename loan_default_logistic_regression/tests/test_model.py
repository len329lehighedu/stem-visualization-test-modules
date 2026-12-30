"""Engine oracle tests for the logistic model (plan cases T-E01 to T-E15, T-SC cases)."""
import math
import unittest

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from engine import data_builder, model
from engine import Engine

ENGINE = Engine(42)
W = ENGINE.fitted


def _loop_counts(p, d, t):
    tp = fp = fn = tn = 0
    for pi, di in zip(p, d):
        r = pi >= t
        if r and di:
            tp += 1
        elif r and not di:
            fp += 1
        elif not r and di:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


class TestModel(unittest.TestCase):
    def test_t_e01_probability_matches_logistic(self):
        """AC1: T-E01 probability equals 1/(1+exp(-s)) within 0.001 on 20 applicants."""
        idx = list(range(0, 2000, 100))[:20]
        s, p = model.predict_proba(W, ENGINE.z[idx])
        for k, i in enumerate(idx):
            sc = W["b0"] + sum(W[f"b{j+1}"] * ENGINE.z[i, j] for j in range(3))
            self.assertAlmostEqual(p[k], 1 / (1 + math.exp(-sc)), delta=0.001)
        zero = model.predict_proba({"b0": 0, "b1": 0, "b2": 0, "b3": 0}, ENGINE.z[:1])[1]
        self.assertAlmostEqual(float(zero[0]), 0.5, delta=0.001)

    def test_t_e02_contributions_sum_to_score(self):
        """AC1: T-E02 contributions sum to the score."""
        out = model.score_one(ENGINE.z[5], W)
        self.assertAlmostEqual(sum(out["contributions"].values()), out["score"], places=9)

    def test_t_e03_decisions_and_grid_totals(self):
        """AC2: T-E03 approved + refused == 2000 at every grid threshold."""
        _, p = ENGINE.probabilities(W)
        for t in np.round(np.arange(1, 100) / 100, 2):
            r = model.decide(p, t)
            self.assertEqual(int(np.sum(~r)) + int(np.sum(r)), 2000)
            self.assertTrue(np.all(r == (p >= t)))

    def test_t_e04_no_one_refused_precision_undefined(self):
        """AC2: T-E04 threshold above all p: precision None, approved 2000."""
        c = ENGINE.confusion(W, 0.995)
        self.assertIsNone(c["precision"])
        self.assertEqual(c["approved"], 2000)

    def test_t_e05_confusion_matches_loop(self):
        """AC3: T-E05 counts equal plain loop at six thresholds, total 2000."""
        _, p = ENGINE.probabilities(W)
        d = ENGINE.defaulted
        for t in (0.01, 0.1, 0.3, 0.5, 0.7, 0.99):
            c = ENGINE.confusion(W, t)
            tp, fp, fn, tn = _loop_counts(p, d, t)
            self.assertEqual((c["TP"], c["FP"], c["FN"], c["TN"]), (tp, fp, fn, tn))
            self.assertEqual(tp + fp + fn + tn, 2000)

    def test_t_e06_metrics_match_independent(self):
        """AC6: T-E06 precision, recall, accuracy match independent values within 1e-9."""
        _, p = ENGINE.probabilities(W)
        d = ENGINE.defaulted
        for t in (0.2, 0.5, 0.8):
            c = ENGINE.confusion(W, t)
            tp, fp, fn, tn = _loop_counts(p, d, t)
            if tp + fp:
                self.assertAlmostEqual(c["precision"], tp / (tp + fp), delta=1e-9)
            if tp + fn:
                self.assertAlmostEqual(c["recall"], tp / (tp + fn), delta=1e-9)
            self.assertAlmostEqual(c["accuracy"], (tp + tn) / 2000, delta=1e-9)

    def test_t_e07_baseline_accuracy(self):
        """AC4: T-E07 baseline TP=0, recall 0, accuracy = 1 - prevalence; rate in 0.09-0.11."""
        b = ENGINE.baseline()
        self.assertEqual(b["TP"], 0)
        self.assertEqual(b["recall"], 0)
        self.assertAlmostEqual(b["accuracy"], 1 - ENGINE.prevalence, delta=0.001)
        self.assertTrue(0.09 <= ENGINE.prevalence <= 0.11)

    def test_t_e08_cost_argmin_matches_independent(self):
        """AC7: T-E08 module argmin equals independent argmin for ratios 1-50."""
        _, p = ENGINE.probabilities(W)
        d = ENGINE.defaulted
        grid = np.round(np.arange(1, 100) / 100, 2)
        for r in (1, 2, 5, 10, 20, 50):
            _, costs, best = model.cost_grid(p, d, r)
            self.assertEqual(len(costs), 99)
            indep = []
            for t in grid:
                _, fp, fn, _ = _loop_counts(p, d, t)
                indep.append(r * fn + fp)
            k = int(np.argmin(indep))
            self.assertEqual(best, float(grid[k]))

    def test_t_e09_optimum_non_increasing(self):
        """AC7: T-E09 optimum non-increasing in ratio; cost at optimum <= nearest 1/(1+r)."""
        _, p = ENGINE.probabilities(W)
        d = ENGINE.defaulted
        bests = []
        for r in (1, 2, 5, 10, 20, 50):
            grid, costs, best = model.cost_grid(p, d, r)
            bests.append(best)
            near = 1 / (1 + r)
            k = int(np.argmin(np.abs(grid - near)))
            self.assertLessEqual(costs[int(round(best * 100)) - 1], costs[k])
        self.assertTrue(all(a >= b for a, b in zip(bests, bests[1:])))

    def test_t_e10_ratio_one_equal_weights(self):
        """AC7: T-E10 ratio 1 gives cost FN+FP and computes without error."""
        _, p = ENGINE.probabilities(W)
        grid, costs, best = model.cost_grid(p, ENGINE.defaulted, 1)
        self.assertTrue(0.01 <= best <= 0.99)
        r = p >= 0.5
        fn = np.sum(~r & ENGINE.defaulted)
        fp = np.sum(r & ~ENGINE.defaulted)
        self.assertEqual(costs[49], fn + fp)

    def test_t_e11_zero_coefficients(self):
        """AC1: T-E11 all coefficients 0 gives p 0.5 with intercept 0."""
        zero = {"b0": 0.0, "b1": 0.0, "b2": 0.0, "b3": 0.0}
        _, p = model.predict_proba(zero, ENGINE.z)
        self.assertTrue(np.allclose(p, 0.5))

    def test_t_e12_fit_matches_scipy_and_truth(self):
        """AC4: T-E12 fit matches scipy minimum within 0.01; n=20000 recovers truth within 0.1."""
        z = ENGINE.z
        y = ENGINE.defaulted.astype(float)

        def nll(b):
            s = b[0] + z @ b[1:]
            return np.sum(np.logaddexp(0, s) - y * s)

        res = minimize(nll, np.zeros(4), method="BFGS", options={"gtol": 1e-8})
        for key, val in zip(("b0", "b1", "b2", "b3"), res.x):
            self.assertAlmostEqual(W[key], val, delta=0.01)
        z2, y2 = data_builder.draw_large_sample(7, 20000)
        big = model.fit_default(z2, y2.astype(bool))
        for key, truth in zip(("b1", "b2", "b3"), data_builder.TRUE_WEIGHTS):
            self.assertAlmostEqual(big[key], truth, delta=0.1)

    def test_t_e13_same_seed_reproduces(self):
        """AC1: T-E13 same seed gives identical data and weights; other seed differs."""
        f1, _, _, _ = data_builder.build_applicants(42)
        f2, _, _, _ = data_builder.build_applicants(42)
        self.assertTrue(f1.equals(f2))
        e2 = Engine(42)
        for key in W:
            self.assertAlmostEqual(W[key], e2.fitted[key], places=12)
        f3, _, _, _ = data_builder.build_applicants(43)
        self.assertFalse(f1.equals(f3))

    def test_t_e14_redraw_and_no_nan(self):
        """AC2: T-E14 data has no NaN/inf and rate in 9-11%."""
        vals = ENGINE.frame[["income_k", "debt_ratio", "years_employed"]].to_numpy(float)
        self.assertTrue(np.all(np.isfinite(vals)))
        self.assertTrue(0.09 <= ENGINE.prevalence <= 0.11)

    def test_t_e15_no_defaulters_recall_undefined(self):
        """AC6: T-E15 no defaulted applicants gives recall None, no exception."""
        c = model.confusion(np.array([True, False]), np.array([False, False]))
        self.assertIsNone(c["recall"])
        self.assertIsNotNone(c["precision"])

    def test_t_sc01_probability_oracle_20_applicants(self):
        """AC1: T-SC01 displayed score and probability match math.exp recomputation."""
        idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        for i in idx:
            out = ENGINE.score_applicant(ENGINE.z[i], W)
            sc = W["b0"] + sum(W[f"b{j+1}"] * ENGINE.z[i, j] for j in range(3))
            self.assertAlmostEqual(out["score"], sc, delta=1e-9)
            self.assertAlmostEqual(out["probability"], 1 / (1 + math.exp(-sc)), delta=0.001)

    def test_t_sc02_loop_oracle_thresholds(self):
        """AC3: T-SC02 counts, precision, recall and accuracy vs plain loop at six thresholds."""
        _, p = ENGINE.probabilities(W)
        d = ENGINE.defaulted
        for t in (0.01, 0.1, 0.3, 0.5, 0.7, 0.99):
            c = ENGINE.confusion(W, t)
            tp, fp, fn, tn = _loop_counts(p, d, t)
            self.assertEqual(c["TP"] + c["FP"] + c["FN"] + c["TN"], 2000)
            self.assertEqual((c["TP"], c["FP"], c["FN"], c["TN"]), (tp, fp, fn, tn))
            if tp + fp:
                self.assertAlmostEqual(c["precision"], tp / (tp + fp), delta=1e-9)
            if tp + fn:
                self.assertAlmostEqual(c["recall"], tp / (tp + fn), delta=1e-9)
            self.assertAlmostEqual(c["accuracy"], (tp + tn) / 2000, delta=1e-9)

    def test_t_sc03_baseline_oracle(self):
        """AC4: T-SC03 baseline accuracy within 0.001 of 1 - rate; rate in 0.89-0.91 band."""
        b = ENGINE.baseline()
        self.assertAlmostEqual(b["accuracy"], 1 - ENGINE.prevalence, delta=0.001)
        self.assertTrue(0.89 <= b["accuracy"] <= 0.91)

    def test_t_sc04_cost_oracle_ratios(self):
        """AC7: T-SC04 module optimum equals independent argmin for 1,2,5,10,20,50."""
        self.test_t_e08_cost_argmin_matches_independent()

    def test_t_sc05_fit_oracle(self):
        """AC4: T-SC05 fit recovers scipy solution within 0.01 and truth within 0.1."""
        self.test_t_e12_fit_matches_scipy_and_truth()

    def test_t_sc06_reset_and_seed_reproduce(self):
        """AC1: T-SC06 fitted weights reproduce probabilities; same seed reproduces data."""
        _, p1 = ENGINE.probabilities(W)
        _, p2 = ENGINE.probabilities(dict(W))
        self.assertTrue(np.array_equal(p1, p2))
        self.test_t_e13_same_seed_reproduces()


if __name__ == "__main__":
    unittest.main()
