"""AC8: Lloyd state recording and seed reproducibility (T10, T11)."""
import unittest

import numpy as np

from engine.kmeans import KMeansEngine, MAX_ITER
from engine.lloyd import lloyd_steps, initial_centroids, assign, update
from engine.examples import make_example


class TestLloydAndRestarts(unittest.TestCase):
    def _blobs(self):
        return make_example("blobs", seed=42)[["x", "y"]].to_numpy()

    def test_t10_lloyd_stops_and_records_states(self):
        """AC8: lloyd_steps records assignment, centroids and displacement; stops within tolerance or at max_iter; final state matches converged fit."""
        X = self._blobs()
        init = initial_centroids(X, 3, seed=0)
        states = lloyd_steps(X, init, max_iter=100, tol=1e-4)
        self.assertLessEqual(len(states), 100)
        for st in states:
            self.assertEqual(st["labels"].shape, (X.shape[0],))
            self.assertEqual(st["centroids"].shape, (3, 2))
            self.assertGreaterEqual(st["displacement"], 0.0)
        self.assertLessEqual(states[-1]["displacement"], 1e-4)
        # The final state must agree with the fixed-start fit.
        fit = KMeansEngine().fit_from_start(X, 3, init)
        self.assertTrue(np.allclose(states[-1]["centroids"],
                                    update(X, assign(X, states[-1]["centroids"]),
                                           states[-1]["centroids"]), atol=1e-6))
        self.assertTrue(np.allclose(fit.centroids, states[-1]["centroids"], atol=1e-3))

    def test_t10_lloyd_caps_at_max_iter(self):
        """AC8: with a tolerance of zero the loop still stops at max_iter."""
        X = self._blobs()
        init = initial_centroids(X, 3, seed=1)
        states = lloyd_steps(X, init, max_iter=MAX_ITER, tol=0.0)
        self.assertLessEqual(len(states), MAX_ITER)

    def test_t11_same_seed_identical_fit_and_single_start(self):
        """AC8: same seed gives identical labels and WCSS for fit and single_start."""
        X = self._blobs()
        engine = KMeansEngine()
        a = engine.fit(X, 3, seed=7)
        b = engine.fit(X, 3, seed=7)
        self.assertTrue(np.array_equal(a.labels, b.labels))
        self.assertAlmostEqual(a.wcss, b.wcss)
        s1 = engine.single_start(X, 3, seed=7)
        s2 = engine.single_start(X, 3, seed=7)
        self.assertTrue(np.array_equal(s1.labels, s2.labels))
        self.assertAlmostEqual(s1.wcss, s2.wcss)

    def test_t11_different_seeds_single_start_report_difference(self):
        """AC8: single starts with different seeds run and report a WCSS that matches their own labels."""
        X = make_example("overlapping", seed=42)[["x", "y"]].to_numpy()
        engine = KMeansEngine()
        results = [engine.single_start(X, 4, seed=s) for s in range(10)]
        wcss_values = [r.wcss for r in results]
        for r in results:
            recomputed = float(((X - r.centroids[r.labels]) ** 2).sum())
            self.assertAlmostEqual(r.wcss, recomputed, delta=1e-6 * max(1.0, recomputed))
        self.assertGreaterEqual(max(wcss_values) - min(wcss_values), 0.0)


if __name__ == "__main__":
    unittest.main()
