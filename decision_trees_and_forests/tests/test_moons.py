"""Engine checks for the moons generator (T-ENG-01, T-ENG-02, T-ENG-07, T-ENG-08 data side)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine import moons  # noqa: E402


class TestMoons(unittest.TestCase):
    """AC1: training and test data shape, columns and reproducibility."""

    def test_tc_eng_01_train_columns_and_reproducible(self):
        """AC1: make_train returns n_points rows, columns x1 x2 label, 0/1 labels, finite, reproducible."""
        df = moons.make_train(100, 0.15, 3)
        self.assertEqual(len(df), 100)
        self.assertEqual(list(df.columns), ["x1", "x2", "label"])
        self.assertTrue(set(df["label"].unique()).issubset({0, 1}))
        self.assertTrue(np.all(np.isfinite(df[["x1", "x2"]].to_numpy())))
        again = moons.make_train(100, 0.15, 3)
        self.assertTrue(df.equals(again))

    def test_tc_eng_02_test_set_size_and_seed(self):
        """AC1: make_test returns exactly 1000 rows and differs from the train seed."""
        test_df = moons.make_test(0.15, 0)
        self.assertEqual(len(test_df), 1000)
        self.assertEqual(list(test_df.columns), ["x1", "x2", "label"])
        train_df = moons.make_train(100, 0.15, 0)
        self.assertFalse(np.allclose(test_df["x1"].to_numpy()[:50], train_df["x1"].to_numpy()[:50]))

    def test_tc_eng_07_depth_one_small_noise_free_data(self):
        """AC3: n=30 with label_noise 0.0 builds without error and gives labels in range."""
        df = moons.make_train(30, 0.0, 0)
        self.assertEqual(len(df), 30)
        self.assertTrue(set(df["label"].unique()).issubset({0, 1}))

    def test_tc_eng_08_zero_noise_fit_predict_ready(self):
        """AC5: label_noise 0.0 with n_points 30 yields a usable frame and grid."""
        df = moons.make_train(30, 0.0, 1)
        xx, yy, pts = moons.grid(20, df)
        self.assertEqual(pts.shape, (400, 2))
        self.assertEqual(xx.shape, (20, 20))


if __name__ == "__main__":
    unittest.main()
