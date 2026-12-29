"""AC6 and AC7: elbow monotonicity, K=1 baseline, uniform-data ratio."""
import unittest

import numpy as np

from engine.kmeans import KMeansEngine
from engine.examples import make_example


class TestElbow(unittest.TestCase):
    def test_tc_eng_08_elbow_monotone_and_k1(self):
        """AC7: WCSS non-increasing (1e-9 slack); K=1 equals total SS about mean."""
        frame = make_example("blobs", seed=42)
        X = frame[["x", "y"]].to_numpy()
        vals = KMeansEngine().elbow(X, seed=0)
        self.assertEqual(len(vals), 10)
        for a, b in zip(vals[:-1], vals[1:]):
            self.assertLessEqual(b, a * (1 + 1e-9) + 1e-9)
        total = float(((X - X.mean(axis=0)) ** 2).sum())
        self.assertAlmostEqual(vals[0] / total, 1.0, delta=1e-9)

    def test_tc_eng_09_zero_wcss_unique_points(self):
        """AC6: WCSS at K = number of distinct points is 0."""
        X = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [5.0, 5.0]])
        res = KMeansEngine().fit(X, 4, seed=0)
        self.assertAlmostEqual(res.wcss, 0.0, places=9)

    def test_tc_eng_35_uniform_ratio(self):
        """AC6: WCSS(K=2)/WCSS(K=1) >= 0.45 in at least 80% of seeds on uniform data."""
        ratios = []
        for seed in range(20):
            X = make_example("uniform", seed=seed)[["x", "y"]].to_numpy()
            vals = KMeansEngine().elbow(X, seed=0)
            ratios.append(vals[1] / vals[0])
        self.assertGreaterEqual(np.mean(np.array(ratios) >= 0.45), 0.8)

    def test_tc_eng_12_predict_errors(self):
        """AC6: predict rejects non-finite and wrong-shape inputs with readable errors."""
        engine = KMeansEngine()
        X = make_example("blobs")[["x", "y"]].to_numpy()
        engine.fit(X, 3, seed=0)
        with self.assertRaises(ValueError):
            engine.predict(np.array([[np.nan, 1.0]]))
        with self.assertRaises(ValueError):
            engine.predict(np.array([[1.0, 2.0, 3.0]]))
        labels = engine.predict(np.array([[8.0, 0.0]]))
        self.assertEqual(labels.shape, (1,))

    def test_tc_eng_22_k_above_distinct_rows(self):
        """AC7: K larger than distinct rows raises a readable error."""
        X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        with self.assertRaises(ValueError):
            KMeansEngine().fit(X, 5, seed=0)


if __name__ == "__main__":
    unittest.main()
