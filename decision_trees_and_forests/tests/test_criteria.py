"""Scientific oracles for AC3, AC5, AC6, AC7 (T-SCI-01 to T-SCI-05)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine import model, moons  # noqa: E402

SEEDS = range(20)


class TestCriteria(unittest.TestCase):
    """Each oracle keeps the thresholds from the brief; shortfalls are reported, not relaxed."""

    def test_tc_sci_01_train_ge_test_minus_tolerance(self):
        """AC3: for 20 seeds, train >= test - 0.02 at every depth in at least 85% of seeds; train curve nondecreasing on average."""
        ok_seeds = 0
        train_curves = []
        for seed in SEEDS:
            train_df = moons.make_train(100, 0.15, seed)
            test_df = moons.make_test(0.15, seed)
            curve = model.depth_curve(train_df, test_df, model.DEPTHS, seed)
            train_curves.append(curve["train_acc"].to_numpy())
            if np.all(curve["train_acc"].to_numpy() >= curve["test_acc"].to_numpy() - 0.02):
                ok_seeds += 1
        self.assertGreaterEqual(ok_seeds / len(SEEDS), 0.95)
        mean_train = np.mean(np.vstack(train_curves), axis=0)
        self.assertTrue(np.all(np.diff(mean_train) >= -1e-9))

    def test_tc_sci_02_noise_raises_gap(self):
        """AC5: mean depth-20 gap at noise 0.30 exceeds gap at 0.0 by at least 0.10 over 20 seeds."""
        gaps_hi, gaps_lo = [], []
        for seed in SEEDS:
            for noise, bucket in ((0.30, gaps_hi), (0.0, gaps_lo)):
                train_df = moons.make_train(100, noise, seed)
                test_df = moons.make_test(noise, seed)
                tree = model.fit_tree(train_df, 20, seed)
                bucket.append(model.gap(tree, train_df, test_df, False))
        self.assertGreaterEqual(np.mean(gaps_hi) - np.mean(gaps_lo), 0.10)

    def test_tc_sci_03_fewer_points_raise_gap(self):
        """AC5: mean depth-20 gap at n=40 exceeds gap at n=400 by at least 0.02 over 20 seeds."""
        gaps_small, gaps_large = [], []
        for seed in SEEDS:
            for npts, bucket in ((40, gaps_small), (400, gaps_large)):
                train_df = moons.make_train(npts, 0.15, seed)
                test_df = moons.make_test(0.15, seed)
                tree = model.fit_tree(train_df, 20, seed)
                bucket.append(model.gap(tree, train_df, test_df, False))
        self.assertGreaterEqual(np.mean(gaps_small) - np.mean(gaps_large), 0.02)

    def test_tc_sci_04_tree_varies_more_than_forest(self):
        """AC6: over 30 redraws at depth 12, tree variance exceeds forest variance in at least 90% of 20 experiments."""
        wins = 0
        for rep in range(20):
            frames = [moons.make_train(100, 0.15, rep * 100 + k) for k in range(30)]
            _, _, pts = moons.grid(60, frames[0])
            tree_v = np.mean(model.prediction_variance(frames, pts, "tree", 12, 50))
            forest_v = np.mean(model.prediction_variance(frames, pts, "forest", 12, 50))
            if tree_v > forest_v:
                wins += 1
        self.assertGreaterEqual(wins / 20, 0.90)

    def test_tc_sci_05_forest_can_overfit(self):
        """AC7: depth 20, noise 0.3, n=100: forest train minus test >= 0.10 in at least 90% of seeds."""
        hits = 0
        for seed in SEEDS:
            train_df = moons.make_train(100, 0.3, seed)
            test_df = moons.make_test(0.3, seed)
            forest = model.fit_forest(train_df, 20, 50, seed)
            if model.gap(forest, train_df, test_df, True) >= 0.10:
                hits += 1
        self.assertGreaterEqual(hits / len(SEEDS), 0.90)


if __name__ == "__main__":
    unittest.main()
