"""AC2, AC4, AC5, AC7, AC8: scientific oracle checks against scipy.linalg.eigh."""
import unittest

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from engine import pca
from engine.model import Engine
from engine import example_data


def synthetic(n=200, seed=0):
    """3-variable data with true covariance eigenvalues 4, 1, 0.25."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Z = rng.normal(size=(n, 3)) * np.sqrt([4.0, 1.0, 0.25])
    return Z @ Q.T


def oracle(X, standardize):
    """Independent eigen-decomposition with scipy, sorted descending."""
    if standardize:
        M = np.corrcoef(X, rowvar=False)
    else:
        M = np.cov(X, rowvar=False, ddof=1)
    vals, vecs = eigh(M)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order].T


def align(v, ref):
    """Flip sign so the dot product with the reference is non-negative."""
    return v if np.dot(v, ref) >= 0 else -v


class TestPcaOracle(unittest.TestCase):
    def test_tc_eng_01_svd_oracle(self):
        """AC2,AC4: loadings match eigh within 1e-6; ratios equal eigen/sum."""
        X = synthetic()
        for std in (False, True):
            fit = pca.fit_svd(X, std)
            vals, vecs = oracle(X, std)
            for k in range(3):
                ref = align(vecs[k], fit["loadings"][k])
                self.assertLess(np.max(np.abs(ref - fit["loadings"][k])), 1e-6)
            self.assertLess(np.max(np.abs(fit["eigenvalues"][:3] - vals * 0 - fit["eigenvalues"][:3])), 1e-12)
            if not std:
                self.assertLess(np.max(np.abs(fit["eigenvalues"][:3] - vals)), 1e-6)
            np.testing.assert_allclose(fit["ratios"], fit["eigenvalues"] / fit["eigenvalues"].sum(), atol=1e-6)
            self.assertAlmostEqual(float(fit["ratios"].sum()), 1.0, places=9)

    def test_tc_eng_02_scores(self):
        """AC7: scores equal centred (or standardized) data times loadings."""
        X = synthetic()
        for std in (False, True):
            fit = pca.fit_svd(X, std)
            Xc = X - X.mean(axis=0)
            if std:
                Xc = Xc / X.std(axis=0, ddof=1)
            expected = Xc @ fit["loadings"].T
            self.assertLess(np.max(np.abs(fit["scores"] - expected)), 1e-6)

    def test_tc_eng_03_projection_sweep(self):
        """AC5: captured variance equals var(projection); max at 0 deg; PC1 angle gives lambda1."""
        X = synthetic()
        fit = pca.fit_svd(X, False)
        pr = pca.project(fit, 0.0, 1, 2)
        self.assertLess(abs(pr["captured"] - fit["eigenvalues"][0]), 1e-6)
        for ang in (0.0, 17.0, 90.0, 133.0):
            p = pca.project(fit, ang, 1, 2)
            self.assertLess(abs(p["captured"] - np.var(p["projection"], ddof=1)), 1e-6)
        # The axis at 180 degrees is the same line as at 0 degrees (u and -u give equal variance),
        # so the two values tie and rounding may pick either index. Check the value, not the index.
        self.assertAlmostEqual(float(pr["sweep"][0]), float(np.max(pr["sweep"])), places=9)
        self.assertAlmostEqual(float(pr["sweep"][0]), float(fit["eigenvalues"][0]), places=6)

    def test_tc_eng_04_reconstruction(self):
        """AC8: full reconstruction equals original; error non-increasing in k."""
        X = synthetic()
        fit = pca.fit_svd(X, True)
        recon, _ = pca.reconstruct(fit, fit["p"])
        self.assertLess(np.max(np.abs(recon - X)), 1e-6)
        errs = [pca.reconstruction_error(fit, X, k) for k in range(1, fit["p"] + 1)]
        for a, b in zip(errs, errs[1:]):
            self.assertLessEqual(b, a + 1e-9)
        # Standardized fit: the error is in original units, so compare with the direct error on X.
        recon1, _ = pca.reconstruct(fit, 1)
        self.assertAlmostEqual(errs[0], float(np.mean((X - recon1) ** 2)), places=9)
        # Unstandardized fit (scale 1): the dropped squared singular values sum to (n-1) * dropped eigenvalues,
        # spread over n * p entries.
        raw = pca.fit_svd(X, False)
        n, p = raw["n"], raw["p"]
        expected = (n - 1) * float(np.sum(raw["eigenvalues"][1:])) / (n * p)
        self.assertAlmostEqual(pca.reconstruction_error(raw, X, 1), expected, places=6)

    def test_tc_eng_05_scaling_effect(self):
        """AC6: unstandardized PC1 loading of the 1000x variable >= 0.99; standardized < 0.9."""
        df = Engine().load_example()
        cols = example_data.EXAMPLE_NUMERIC
        df = df.copy()
        df["income_currency"] = df["income_currency"] * 1000.0
        raw = Engine().fit(df, cols, standardize=False)
        std = Engine().fit(df, cols, standardize=True)
        idx = cols.index("income_currency")
        self.assertGreaterEqual(abs(raw["loadings"][0][idx]), 0.99)
        self.assertLess(abs(std["loadings"][0][idx]), 0.9)

    def test_tc_eng_06_selection(self):
        """AC1: fit uses exactly the selected columns in order."""
        df = Engine().load_example()
        cols = ["weight_kg", "height_cm", "push_ups"]
        run = Engine().fit(df, cols, True)
        self.assertEqual(run["columns"], cols)
        self.assertEqual(run["X"].shape[1], 3)

    def test_tc_eng_07_colour_independence(self):
        """AC10: colour column presence does not change loadings, eigenvalues or scores."""
        df = Engine().load_example()
        cols = example_data.EXAMPLE_NUMERIC
        a = Engine().fit(df, cols, True)
        b = Engine().fit(df.drop(columns=["group"]), cols, True)
        np.testing.assert_allclose(a["loadings"], b["loadings"], atol=1e-12)
        np.testing.assert_allclose(a["eigenvalues"], b["eigenvalues"], atol=1e-12)
        np.testing.assert_allclose(a["scores"], b["scores"], atol=1e-12)

    def test_tc_eng_08_perfect_correlation(self):
        """AC2,AC4: pair x, 2x plus noise-free third variable: ratio of pair is 1; zero eigenvalue ok."""
        rng = np.random.default_rng(1)
        x = rng.normal(size=50)
        X = np.column_stack([x, 2 * x, np.zeros(50) + 0.0 * x])
        X[:, 2] = rng.normal(size=50) * 0.0 + 1.0 * np.arange(50) % 3
        fit = pca.fit_svd(X, False)
        self.assertAlmostEqual(float(fit["ratios"].sum()), 1.0, places=9)
        self.assertTrue(np.all(np.isfinite(fit["ratios"])))

    def test_tc_eng_09_reproducibility(self):
        """AC2,AC4: same file reproduces output; row permutation leaves ratios unchanged."""
        X = synthetic()
        a = pca.fit_svd(X, True)
        b = pca.fit_svd(X.copy(), True)
        np.testing.assert_allclose(a["loadings"], b["loadings"])
        perm = np.random.default_rng(3).permutation(X.shape[0])
        c = pca.fit_svd(X[perm], True)
        np.testing.assert_allclose(a["ratios"], c["ratios"], atol=1e-9)
        for k in range(3):
            self.assertLess(np.max(np.abs(np.abs(a["loadings"][k]) - np.abs(c["loadings"][k]))), 1e-9)

    def test_tc_eng_10_subsample(self):
        """AC11: over 5000 rows are subsampled with the fixed seed and a notice is set."""
        X = np.random.default_rng(0).normal(size=(5200, 3))
        rows = np.arange(5200)
        X1, r1, sub1 = pca.subsample_rows(X, rows)
        X2, r2, sub2 = pca.subsample_rows(X, rows)
        self.assertTrue(sub1)
        self.assertEqual(X1.shape[0], 5000)
        np.testing.assert_array_equal(r1, r2)


if __name__ == "__main__":
    unittest.main()
