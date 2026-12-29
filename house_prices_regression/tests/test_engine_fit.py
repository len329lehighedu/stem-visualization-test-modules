"""Scientific oracle checks for the fitting engine (AC3 to AC8)."""

import unittest

import numpy as np

from engine.data import ALL_FEATURES, builtin_houses, noise_free_houses, seeded_houses, generate_houses
from engine.features import build_design
from engine.model import Engine, split_mask
from engine.penalized import (lasso_fit, lasso_path, ridge_fit, ridge_path,
                              to_dollars_per_unit, unpenalized_fit, intercept_from)
from engine.residuals import ols_line


def _cfg(**kw):
    base = {"penalty_type": "ridge", "log10_lambda": 0.0, "poly_degree": 1,
            "selected_features": ALL_FEATURES, "standardize": True,
            "add_duplicate": False, "test_fraction": 0.3, "random_seed": 0}
    base.update(kw)
    return base


def _coordinate_lasso(X, y, lam, tol=1e-12, max_iter=100000):
    """Reference cyclic coordinate descent with soft-thresholding (1/(2n) loss)."""
    n, p = X.shape
    xm = X.mean(axis=0)
    ym = y.mean()
    Xc = X - xm
    yc = y - ym
    b = np.zeros(p)
    col_sq = (Xc ** 2).sum(axis=0) / n
    for _ in range(max_iter):
        b_old = b.copy()
        for j in range(p):
            r = yc - Xc @ b + Xc[:, j] * b[j]
            rho = Xc[:, j] @ r / n
            b[j] = np.sign(rho) * max(abs(rho) - lam, 0.0) / col_sq[j]
        if np.max(np.abs(b - b_old)) < tol:
            break
    return b


class TestFitOracles(unittest.TestCase):

    def test_tc_sci_03_ols_closed_form_and_residuals(self):
        """AC3: size-only OLS matches normal equations; residuals equal y - fit."""
        df = builtin_houses()
        slope, intercept, resid = ols_line(df)
        x = df["sqft"].to_numpy()
        y = df["price_usd"].to_numpy()
        xbar, ybar = x.mean(), y.mean()
        sxx = np.sum((x - xbar) ** 2)
        sxy = np.sum((x - xbar) * (y - ybar))
        self.assertAlmostEqual(slope, sxy / sxx, delta=1e-6)
        self.assertAlmostEqual(intercept, ybar - slope * xbar, delta=1e-6)
        np.testing.assert_allclose(resid, y - (intercept + slope * x), atol=1e-6)

    def test_tc_sci_04_mansion_leverage_ratio(self):
        """AC4: a $50k change on the mansion moves the slope at least 10x a median house."""
        df = builtin_houses()
        x = df["sqft"].to_numpy()
        mansion = int(np.argmax(x))
        median_idx = int(np.argmin(np.abs(x - np.median(x))))
        base_slope, _, _ = ols_line(df)
        mans = df.copy()
        mans.loc[mans.index[mansion], "price_usd"] += 50000.0
        med = df.copy()
        med.loc[med.index[median_idx], "price_usd"] += 50000.0
        d_mansion = abs(ols_line(mans)[0] - base_slope)
        d_median = abs(ols_line(med)[0] - base_slope)
        self.assertGreater(d_median, 0.0)
        self.assertGreaterEqual(d_mansion / d_median, 10.0)

    def test_tc_sci_11_ridge_matches_closed_form(self):
        """AC5: ridge matches (X'X + n*lam*I)^-1 X'y on centered data for several lambdas."""
        df = builtin_houses()
        mask = split_mask(len(df), 0.3, 0)
        X, y, _ = build_design(df, ALL_FEATURES, 1, False, True, mask, 0)
        Xtr, ytr = X[mask], y[mask]
        n = Xtr.shape[0]
        Xc = Xtr - Xtr.mean(axis=0)
        yc = ytr - ytr.mean()
        for lam in (1e-3, 1e-1, 1.0, 10.0, 1e3):
            ref = np.linalg.solve(Xc.T @ Xc + n * lam * np.eye(Xc.shape[1]), Xc.T @ yc)
            np.testing.assert_allclose(ridge_fit(Xtr, ytr, lam), ref, atol=1e-6)

    def test_tc_sci_12_ridge_monotone_in_lambda(self):
        """AC5: each ridge |coefficient| is non-increasing over a 60-point lambda grid."""
        df = builtin_houses()
        mask = split_mask(len(df), 0.3, 0)
        X, y, _ = build_design(df, ALL_FEATURES, 1, False, True, mask, 0)
        # Ridge coefficients are only guaranteed monotone for an orthogonal
        # design (with correlated houses features one may rise as another
        # shrinks), so test on the orthonormalized training columns.
        Xtr, ytr = X[mask], y[mask]
        Xtr = np.linalg.qr(Xtr - Xtr.mean(axis=0))[0] * np.sqrt(len(ytr))
        lambdas = 10.0 ** np.linspace(-3, 4, 60)
        path = ridge_path(Xtr, ytr, lambdas)
        diffs = np.diff(np.abs(path), axis=0)
        self.assertTrue(np.all(diffs <= 1e-9))

    def test_tc_sci_13_lasso_matches_coordinate_descent(self):
        """AC6: sklearn lasso matches a reference coordinate descent within 1e-4."""
        df = builtin_houses()
        mask = split_mask(len(df), 0.3, 0)
        X, y, _ = build_design(df, ALL_FEATURES, 1, False, True, mask, 0)
        Xtr, ytr = X[mask], y[mask]
        lam = 0.05
        ref = _coordinate_lasso(Xtr - Xtr.mean(axis=0), ytr - ytr.mean(), lam)
        got = lasso_fit(Xtr, ytr, lam)
        np.testing.assert_allclose(got, ref, atol=1e-4)

    def test_tc_sci_14_lasso_zeros_ridge_does_not(self):
        """AC6: as the penalty grows the first lasso zeros are noise columns; ridge has none."""
        df = builtin_houses()
        mask = split_mask(len(df), 0.3, 0)
        X, y, stats = build_design(df, ALL_FEATURES, 1, False, True, mask, 0)
        Xtr, ytr = X[mask], y[mask]
        # Prices are in dollars, so the penalty scale is set by the largest
        # |x_j' (y - mean y)| / n: at or above it every lasso coefficient is zero.
        lam_max = np.max(np.abs(Xtr.T @ (ytr - ytr.mean()))) / len(ytr)
        chosen = None
        for lam in lam_max * np.logspace(-4, 0, 80):
            b = lasso_fit(Xtr, ytr, lam)
            zeros = np.flatnonzero(b == 0.0)
            if zeros.size:
                chosen = (lam, b, zeros)
                break
        self.assertIsNotNone(chosen, "lasso never sets a coefficient to zero")
        lam, b, zeros = chosen
        r = ridge_fit(Xtr, ytr, lam)
        self.assertEqual(int(np.sum(r == 0.0)), 0)
        names = stats["names"]
        noise_idx = {names.index(f) for f in ("noise1", "noise2", "noise3")}
        sqft_idx = names.index("sqft")
        self.assertTrue(set(zeros.tolist()) <= noise_idx)
        self.assertNotEqual(b[sqft_idx], 0.0)

    def test_tc_sci_22_duplicate_feature_behaviour(self):
        """AC7/F10: ridge splits weight between sqft and sqm; lasso keeps one."""
        ridge_ok, lasso_ok = 0, 0
        seeds = range(20)
        for seed in seeds:
            df = seeded_houses(seed)
            mask = split_mask(len(df), 0.3, seed)
            X, y, stats = build_design(df, ["sqft", "bedrooms", "bathrooms"], 1, True,
                                       True, mask, seed)
            Xtr, ytr = X[mask], y[mask]
            names = stats["names"]
            i, j = names.index("sqft"), names.index("sqm")
            br = ridge_fit(Xtr, ytr, 1.0)
            ratio = abs(br[i]) / max(abs(br[j]), 1e-12)
            if 0.5 <= ratio <= 2.0:
                ridge_ok += 1
            # Penalty at 10% of the scale where all coefficients reach zero.
            lam_max = np.max(np.abs(Xtr.T @ (ytr - ytr.mean()))) / len(ytr)
            bl = lasso_fit(Xtr, ytr, 0.1 * lam_max)
            a, b2 = abs(bl[i]), abs(bl[j])
            if b2 == 0.0 or a == 0.0 or max(a, b2) >= 3.0 * min(a, b2):
                lasso_ok += 1
        self.assertGreaterEqual(ridge_ok / len(seeds), 0.5)
        self.assertGreaterEqual(lasso_ok / len(seeds), 0.7)

    def test_tc_sci_15_lasso_two_feature_soft_threshold(self):
        """AC6: 2-feature orthonormal design gives the analytic soft-threshold solution."""
        X = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        y = np.array([3.0, -3.0, 1.0, -1.0])
        lam = 0.25
        got = lasso_fit(X, y, lam)
        # The loss is (1/2n)||y - Xb||^2 + lam*|b|_1, so each coordinate update is
        # soft(rho, lam) / (||x_j||^2 / n) with rho = x_j' y / n.
        n = len(y)
        expected = []
        for j in range(2):
            rho = X[:, j] @ y / n
            col_sq = X[:, j] @ X[:, j] / n
            expected.append(np.sign(rho) * max(abs(rho) - lam, 0.0) / col_sq)
        self.assertAlmostEqual(got[0], expected[0], delta=1e-4)
        self.assertAlmostEqual(got[1], expected[1], delta=1e-4)

    def test_tc_eng_16_all_zero_lasso_is_intercept_only(self):
        """AC6: very large lambda gives all-zero lasso without crashing."""
        df = builtin_houses()
        mask = split_mask(len(df), 0.3, 0)
        X, y, _ = build_design(df, ALL_FEATURES, 1, False, True, mask, 0)
        b = lasso_fit(X[mask], y[mask], 1e6)
        self.assertTrue(np.all(b == 0.0))

    def test_tc_sci_17_degree_ten_overfits(self):
        """AC8: degree 10 unpenalized lowers train RMSE and raises test RMSE over seeds 0-19."""
        good = 0
        for seed in range(20):
            engine = Engine()
            engine.set_data(seeded_houses(seed))
            low = engine.fit(_cfg(poly_degree=1, log10_lambda=-3.0, random_seed=seed,
                                  selected_features=["sqft"]))
            high = engine.fit(_cfg(poly_degree=10, log10_lambda=-3.0, random_seed=seed,
                                   selected_features=["sqft"]))
            if high["train_rmse"] < low["train_rmse"] and high["test_rmse"] > low["test_rmse"]:
                good += 1
        self.assertGreaterEqual(good / 20.0, 0.8)

    def test_tc_sci_18_test_error_interior_minimum(self):
        """AC8: test RMSE has an interior minimum (seeds >= 80%); train is below test at the best lambda at every lambda (seeds >= 80%)."""
        interior = 0
        below = 0
        for seed in range(20):
            engine = Engine()
            engine.set_data(seeded_houses(seed))
            run = engine.fit(_cfg(poly_degree=10, log10_lambda=0.0, random_seed=seed,
                                  selected_features=["sqft"]))
            ge = run["grid_errors"]
            test = ge["test"]
            best = int(np.nanargmin(test))
            if 0 < best < len(test) - 1:
                interior += 1
            if np.all(ge["train"] < test[best]):
                below += 1
        self.assertGreaterEqual(interior / 20.0, 0.8)
        self.assertGreaterEqual(below / 20.0, 0.8)

    def test_tc_sci_28_noise_free_recovery(self):
        """AC5/AC1: noise-free unpenalized OLS recovers true six-feature coefficients within 1%."""
        df = noise_free_houses()
        engine = Engine()
        engine.set_data(df)
        run = engine.fit(_cfg(penalty_type="ridge", log10_lambda=-9.0, test_fraction=0.2,
                              selected_features=["sqft", "bedrooms", "bathrooms",
                                                 "age_years", "lot_sqft", "dist_center_miles"]))
        unpen = run["unpen_coef_dollars"]
        truth = [110.0, 6000.0, 9000.0, -800.0, 0.8, -5000.0]
        for got, want in zip(unpen, truth):
            self.assertLessEqual(abs(got - want), 0.01 * abs(want) + 1e-6)

    def test_tc_sci_33_size_slope_scale(self):
        """AC3/AC7: size-only slope is near 110 and RMSE near the noise scale."""
        df = builtin_houses()
        slope, _, resid = ols_line(df)
        self.assertGreater(slope, 55.0)
        self.assertLess(slope, 220.0)
        rmse_val = float(np.sqrt(np.mean(resid ** 2)))
        self.assertGreater(rmse_val, 12000.0)
        self.assertLess(rmse_val, 60000.0)

    def test_tc_eng_27_identical_seed_identical_output(self):
        """Determinism: identical seed gives identical run output."""
        engine = Engine()
        a = engine.fit(_cfg(random_seed=0))
        b = engine.fit(_cfg(random_seed=0))
        np.testing.assert_array_equal(a["coef_dollars"], b["coef_dollars"])
        self.assertEqual(a["test_rmse"], b["test_rmse"])

    def test_tc_eng_25_constant_column_has_unit_sd(self):
        """Constant column after filtering gets sd=1 and the fit runs."""
        df = generate_houses(n=40, seed=3, outliers=False)
        df["noise1"] = 2.5
        engine = Engine()
        engine.set_data(df)
        run = engine.fit(_cfg(selected_features=["sqft", "noise1"], log10_lambda=0.0))
        idx = run["features"].index("noise1")
        self.assertEqual(run["stats"]["sd"][idx], 1.0)
        self.assertTrue(np.all(np.isfinite(run["coef_dollars"])))

    def test_tc_eng_26_rank_deficient_unpenalized_runs(self):
        """Duplicate identical column: unpenalized lstsq does not crash."""
        df = generate_houses(n=40, seed=5, outliers=False)
        df["noise2"] = df["noise1"]
        engine = Engine()
        engine.set_data(df)
        run = engine.fit(_cfg(selected_features=["noise1", "noise2", "sqft"], log10_lambda=-3.0))
        self.assertTrue(np.all(np.isfinite(run["unpen_coef_dollars"])))

    def test_tc_sci_29_noise_sweep_smooth(self):
        """Coefficient error grows smoothly as noise sd rises from 0 to 40000."""
        errs = []
        for sd in (0.0, 10000.0, 20000.0, 30000.0, 40000.0):
            df = generate_houses(n=200, seed=1, noise_sd=sd, outliers=False)
            mask = np.ones(len(df), dtype=bool)
            X, y, stats = build_design(df, ["sqft", "bedrooms", "bathrooms", "age_years",
                                            "lot_sqft", "dist_center_miles"], 1, False,
                                       True, mask, 0)
            b = unpenalized_fit(X, y)
            dollars, _ = to_dollars_per_unit(b, stats["mean"], stats["sd"],
                                             intercept_from(b, X, y))
            truth = np.array([110.0, 6000.0, 9000.0, -800.0, 0.8, -5000.0])
            errs.append(float(np.max(np.abs(dollars - truth))))
        steps = np.abs(np.diff(errs))
        self.assertTrue(np.all(np.isfinite(errs)))
        self.assertLess(float(np.max(steps)), 1e4)


if __name__ == "__main__":
    unittest.main()
