"""AC5 and AC6: fixed-start oracle and blob recovery."""
import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans

from engine.kmeans import KMeansEngine
from engine.lloyd import lloyd_steps, wcss
from engine.prepare import clean
from engine.examples import make_example


def blobs(seed=42):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [4.0, 7.0]])
    labels = np.repeat(np.arange(3), 50)
    X = centers[labels] + rng.normal(0, 0.5, size=(150, 2))
    return X, labels, centers


class TestOracle(unittest.TestCase):
    def test_tc_eng_31_fixed_start_oracle(self):
        """AC5/AC6: fixed-start engine matches independent Lloyd (ARI 1, centroids 1e-6)."""
        X, _, _ = blobs(42)
        init = X[[0, 60, 120]].copy()
        engine = KMeansEngine()
        for data in (X, (X - X.mean(0)) / X.std(0)):
            res = engine.fit_from_start(data, 3, init)
            states = lloyd_steps(data, init)
            final = states[-1]
            from engine.lloyd import assign, update
            lab = assign(data, final["centroids"])
            cen = update(data, lab, final["centroids"])
            self.assertAlmostEqual(adjusted_rand_score(res.labels, lab), 1.0)
            self.assertTrue(np.allclose(res.centroids, cen, atol=1e-6))
            self.assertAlmostEqual(res.wcss, wcss(data, lab, cen), delta=1e-6 * max(1.0, res.wcss))

    def test_tc_eng_33_blob_recovery(self):
        """AC6: ARI >= 0.95 for at least 90% of seeds 0..19; centroids within 0.3."""
        X, labels, centers = blobs(42)
        good = 0
        for seed in range(20):
            model = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=seed)
            model.fit(X)
            ari = adjusted_rand_score(labels, model.labels_)
            order = [int(np.argmin(np.linalg.norm(model.cluster_centers_ - c, axis=1))) for c in centers]
            dist = np.max(np.linalg.norm(model.cluster_centers_[order] - centers, axis=1))
            if ari >= 0.95 and dist <= 0.3:
                good += 1
        self.assertGreaterEqual(good / 20, 0.9)

    def test_tc_eng_32_standardization_contrast(self):
        """AC5: unstandardized ARI < 0.3, standardized >= 0.9 on unequal-scale data."""
        frame = make_example("unequal_scales", seed=7)
        good = 0
        for seed in range(20):
            raw = clean(frame, "x", "y", "drop", False)
            std = clean(frame, "x", "y", "drop", True)
            lab_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=seed).fit(raw.X).labels_
            lab_std = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=seed).fit(std.X).labels_
            y_groups = frame["group"].astype("category").cat.codes.to_numpy()
            if adjusted_rand_score(y_groups, lab_raw) < 0.3 and adjusted_rand_score(y_groups, lab_std) >= 0.9:
                good += 1
        self.assertGreaterEqual(good / 20, 0.8)

    def test_tc_eng_37_same_seed_identical(self):
        """AC6: same seed gives identical fit on the 3-blob data."""
        X, _, _ = blobs(42)
        engine = KMeansEngine()
        a = engine.fit(X, 3, seed=5)
        b = engine.fit(X, 3, seed=5)
        self.assertTrue(np.array_equal(a.labels, b.labels))
        self.assertAlmostEqual(a.wcss, b.wcss)


if __name__ == "__main__":
    unittest.main()
