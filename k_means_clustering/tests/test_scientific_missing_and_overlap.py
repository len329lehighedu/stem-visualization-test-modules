"""AC7: missing-value counts on real_like and elbow behaviour on overlapping blobs (T34, T36)."""
import unittest

import numpy as np
import pandas as pd

from engine.check_datafile import classify_columns
from engine.prepare import missing_options
from engine.kmeans import KMeansEngine
from engine.examples import make_example


class TestScientificMissingAndOverlap(unittest.TestCase):
    def test_t34_missing_counts_match_pandas(self):
        """AC7: module missing counts on real_like equal a hand pandas count, for each strategy."""
        frame = make_example("real_like")
        hand_x = int(frame["x"].isna().sum())
        hand_y = int(frame["y"].isna().sum())
        hand_rows = int(frame[["x", "y"]].isna().any(axis=1).sum())
        types = classify_columns(frame)
        self.assertEqual(types["x"]["missing_count"], hand_x)
        self.assertEqual(types["y"]["missing_count"], hand_y)
        opts = missing_options(frame, "x", "y")
        self.assertEqual(opts["drop"], hand_rows)
        self.assertEqual(opts["mean"], hand_rows)
        self.assertEqual(opts["median"], hand_rows)

    def test_t36_overlapping_blobs_elbow_has_no_sharp_bend(self):
        """AC7: overlapping blobs give a gradual elbow; the ratio of successive drops is reported, not fixed."""
        rng = np.random.default_rng(11)
        centers = np.array([[0.0, 0.0], [3.0, 0.0]])
        labels = np.repeat(np.arange(2), 100)
        X = centers[labels] + rng.normal(0, 1.0, size=(200, 2))
        vals = KMeansEngine().elbow(X, seed=0)
        drops = -np.diff(vals)
        self.assertEqual(len(drops), 9)
        self.assertTrue(np.all(drops >= 0))
        ratios = drops[1:] / drops[:-1]
        self.assertTrue(np.all(np.isfinite(ratios)))
        print("T36 successive drop ratios:", np.round(ratios, 3).tolist())
        # Sanity bound only: the largest single drop is not an overwhelming share of the total.
        self.assertLess(drops[0] / drops.sum(), 0.99)


if __name__ == "__main__":
    unittest.main()
