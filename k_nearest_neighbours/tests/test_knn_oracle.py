"""AC1 oracle checks: kNN predictions against brute-force reference."""
import unittest

import numpy as np

from engine.datasets import make_layout
from engine.knn import knn_all_k, knn_predict
from engine.reference import reference_predict

try:
    from sklearn.neighbors import KNeighborsClassifier
except ImportError:  # pragma: no cover
    KNeighborsClassifier = None


class TestKnnOracle(unittest.TestCase):
    """AC1: predictions match the independent reference exactly."""

    def test_tc_01_matches_reference(self):
        """TC01 AC1: blobs and moons, seeds 0-4, n_train in {30,100,300}, reference agrees exactly."""
        rng = np.random.default_rng(5)
        for layout in ("blobs", "moons"):
            for seed in range(5):
                for n in (30, 100, 300):
                    tx, ty = make_layout(layout, n, seed, 0.1)
                    qx, _ = make_layout(layout, 200, 99 + seed, 0.0)
                    test_x, _ = make_layout(layout, 400, 77, 0.0)
                    queries = np.vstack([qx, test_x])
                    ks = sorted({1, 2, 3, 4, 5, 10, 25, n})
                    k_max = max(ks)
                    all_pred = knn_all_k(tx, ty, queries, k_max)
                    for k in ks:
                        ref = [reference_predict(tx.tolist(), ty.tolist(), q.tolist(), k)
                               for q in queries]
                        mism = int(np.sum(all_pred[k - 1] != np.array(ref)))
                        self.assertEqual(mism, 0, f"{layout} seed={seed} n={n} k={k}")
                    self.assertIsNotNone(rng)

    def test_tc_02_odd_k_matches_sklearn(self):
        """TC02 AC1: odd k agrees with sklearn brute on the same data."""
        if KNeighborsClassifier is None:
            self.skipTest("sklearn not installed")
        for layout in ("blobs", "moons"):
            tx, ty = make_layout(layout, 100, 2, 0.1)
            test_x, _ = make_layout(layout, 400, 77, 0.0)
            for k in (1, 3, 5, 25):
                clf = KNeighborsClassifier(n_neighbors=k, algorithm="brute", metric="euclidean")
                clf.fit(tx, ty)
                sk = clf.predict(test_x)
                ours = knn_predict(tx, ty, test_x, k)
                self.assertEqual(int(np.sum(sk != ours)), 0, f"{layout} k={k}")

    def test_tc_03_even_k_tie_goes_to_nearest(self):
        """TC03 AC1: even-k tie is decided by the nearest neighbour."""
        tx = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0], [5.0, 0.0]])
        ty = np.array([1, 0, 0, 1, 1, 0])
        # Query at x=0.4: order 0(1), 1(0), 2(0), 3(1). k=2 tie -> class of nearest (1).
        q = np.array([[0.4, 0.0]])
        self.assertEqual(int(knn_predict(tx, ty, q, 2)[0]), 1)
        # Query at x=1.6: order 1(0), 2(0), 0(1), 3(1). k=2 tie -> class 0.
        q2 = np.array([[1.6, 0.0]])
        self.assertEqual(int(knn_predict(tx, ty, q2, 2)[0]), 0)

    def test_tc_16_determinism(self):
        """TC16 AC1: same seed gives identical data and predictions."""
        a = make_layout("moons", 100, 3, 0.2)
        b = make_layout("moons", 100, 3, 0.2)
        self.assertTrue(np.array_equal(a[0], b[0]))
        self.assertTrue(np.array_equal(a[1], b[1]))
        test_x, _ = make_layout("moons", 400, 77, 0.0)
        p1 = knn_predict(a[0], a[1], test_x, 5)
        p2 = knn_predict(b[0], b[1], test_x, 5)
        self.assertTrue(np.array_equal(p1, p2))

    def test_tc_17_k_equals_n_predicts_majority(self):
        """TC17 AC1: k=n_train predicts the majority class; test error about 0.5."""
        # n=101 gives 51 vs 50 points, so the vote has a clear majority.
        # With n=100 the classes are exactly balanced: the vote is a tie and
        # the plan's tie rule (nearest neighbour wins) applies instead.
        tx, ty = make_layout("blobs", 101, 0, 0.0)
        test_x, test_y = make_layout("blobs", 400, 77, 0.0)
        pred = knn_predict(tx, ty, test_x, len(tx))
        majority = int(np.bincount(ty).argmax())
        self.assertTrue(np.all(pred == majority))
        self.assertAlmostEqual(float(np.mean(pred != test_y)), 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
