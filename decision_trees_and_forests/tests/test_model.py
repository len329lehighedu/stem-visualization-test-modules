"""Engine checks for the model: split, vote, seeds and timing (T-ENG-03 to T-ENG-06, T-ENG-09 to T-ENG-11)."""
import os
import sys
import time
import unittest

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine import model, moons  # noqa: E402


def gini_best_threshold(x, y):
    """Hand-written Gini scan: midpoint threshold minimizing weighted impurity."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    best_t, best_score = None, np.inf
    for i in range(1, len(xs)):
        if xs[i] == xs[i - 1]:
            continue
        left, right = ys[:i], ys[i:]
        score = 0.0
        for part in (left, right):
            p = np.mean(part)
            score += len(part) / len(ys) * (1.0 - (p ** 2 + (1 - p) ** 2))
        if score < best_score - 1e-12:
            best_score = score
            best_t = (xs[i] + xs[i - 1]) / 2.0
    return best_t


class TestModel(unittest.TestCase):
    """Split correctness, hard vote and determinism."""

    def test_tc_eng_03_depth_one_matches_gini_scan(self):
        """AC1: depth-1 tree on the hand 8-point data picks the same first threshold as a Gini scan."""
        df = moons.hand_dataset()
        tree = model.fit_tree(df, 1, 0)
        expected = gini_best_threshold(df["x1"].to_numpy(), df["label"].to_numpy())
        threshold = tree.tree_.threshold[0]
        self.assertAlmostEqual(float(threshold), float(expected), places=9)

    def test_tc_eng_04_hard_vote_matches_hand_count(self):
        """AC8: hard_vote equals a hand-computed majority over estimators_ on every grid point."""
        df = moons.make_train(100, 0.15, 2)
        forest = model.fit_forest(df, 6, 15, 0)
        _, _, pts = moons.grid(30, df)
        votes = np.array([est.predict(pts) for est in forest.estimators_])
        counts = votes.sum(axis=0)
        hand = (counts * 2 >= votes.shape[0]).astype(int)
        self.assertTrue(np.array_equal(hand, model.hard_vote(forest, pts)))

    def test_tc_eng_05_full_depth_vote_agrees_with_sklearn(self):
        """AC8: fully grown forest vote agrees with RandomForestClassifier.predict on >=95% of points."""
        df = moons.make_train(100, 0.15, 4)
        forest = model.fit_forest(df, 40, 50, 0)
        _, _, pts = moons.grid(60, df)
        native = forest.predict(pts)
        vote = model.hard_vote(forest, pts)
        self.assertGreaterEqual(float(np.mean(native == vote)), 0.95)

    def test_tc_eng_06_depth_curve_shape_and_trend(self):
        """AC3: depth_curve covers depths 1..20 and train accuracy is nondecreasing on average."""
        train_df = moons.make_train(100, 0.15, 5)
        test_df = moons.make_test(0.15, 5)
        curve = model.depth_curve(train_df, test_df, model.DEPTHS, 0)
        self.assertEqual(list(curve["max_depth"]), list(range(1, 21)))
        self.assertEqual(list(curve.columns), ["max_depth", "train_acc", "test_acc"])
        self.assertTrue(np.all(np.diff(curve["train_acc"].to_numpy()) >= -1e-9))

    def test_tc_eng_09_single_tree_forest_works(self):
        """AC4: n_trees=1 fits and the hard vote returns valid labels."""
        df = moons.make_train(60, 0.1, 6)
        forest = model.fit_forest(df, 5, 1, 0)
        _, _, pts = moons.grid(20, df)
        labels = model.hard_vote(forest, pts)
        self.assertEqual(len(labels), 400)
        self.assertTrue(set(np.unique(labels)).issubset({0, 1}))

    def test_tc_eng_11_same_seed_identical_predictions(self):
        """AC1: the same seed reproduces identical tree and forest predictions."""
        df = moons.make_train(100, 0.15, 7)
        _, _, pts = moons.grid(40, df)
        t1 = model.fit_tree(df, 8, 3).predict(pts)
        t2 = model.fit_tree(df, 8, 3).predict(pts)
        self.assertTrue(np.array_equal(t1, t2))
        f1 = model.hard_vote(model.fit_forest(df, 8, 20, 3), pts)
        f2 = model.hard_vote(model.fit_forest(df, 8, 20, 3), pts)
        self.assertTrue(np.array_equal(f1, f2))

    def test_tc_eng_timing_fit_under_two_seconds(self):
        """Sanity: a default-case fit of tree and forest is under 2 s."""
        df = moons.make_train(100, 0.15, 0)
        start = time.time()
        model.fit_tree(df, 12, 0)
        model.fit_forest(df, 12, 50, 0)
        self.assertLess(time.time() - start, 2.0)


if __name__ == "__main__":
    unittest.main()
