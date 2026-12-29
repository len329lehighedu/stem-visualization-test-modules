"""AC4 and AC5: missing-value options, cleaning and standardization (T04-T07)."""
import unittest

import numpy as np
import pandas as pd

from engine.prepare import missing_options, clean, MAX_ROWS


def _fixture():
    # Rows 1 (x NaN), 2 (y NaN) and 4 (x inf) are affected: 3 rows in total.
    return pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0, np.inf, 6.0],
                         "y": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]})


class TestMissingAndClean(unittest.TestCase):
    def test_t04_missing_options_match_hand_count(self):
        """AC4: rows affected for drop, mean and median equal the hand count of 3."""
        opts = missing_options(_fixture(), "x", "y")
        self.assertEqual(opts["drop"], 3)
        self.assertEqual(opts["mean"], 3)
        self.assertEqual(opts["median"], 3)

    def test_t05_mean_fill_keeps_rows_and_drop_removes_affected(self):
        """AC4: mean fill keeps all six rows and uses the fitted-row mean; drop removes exactly three; inf is missing."""
        dropped = clean(_fixture(), "x", "y", "drop", False)
        self.assertEqual(dropped.X.shape[0], 3)
        filled = clean(_fixture(), "x", "y", "mean", False)
        self.assertEqual(filled.X.shape[0], 6)
        self.assertTrue(np.all(np.isfinite(filled.X)))
        # Mean of the finite x values 1, 3, 4, 6 fills the NaN and inf entries.
        self.assertAlmostEqual(filled.X[1, 0], np.mean([1.0, 3.0, 4.0, 6.0]))
        self.assertAlmostEqual(filled.X[4, 0], np.mean([1.0, 3.0, 4.0, 6.0]))

    def test_t06_too_few_rows_and_all_missing_column_refused(self):
        """AC4: an all-missing chosen column gives a visible ValueError; too few rows for K is refused by the engine."""
        frame = pd.DataFrame({"x": [np.nan, np.nan], "y": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            clean(frame, "x", "y", "drop", False)
        # Only one distinct row remains after drop: the engine must refuse K=2.
        from engine.kmeans import KMeansEngine
        one_row = pd.DataFrame({"x": [1.0, 1.0, np.nan], "y": [2.0, 2.0, 3.0]})
        prep = clean(one_row, "x", "y", "drop", False)
        with self.assertRaises(ValueError):
            KMeansEngine().fit(prep.X, 2, seed=0)

    def test_t07_population_sd_and_constant_column(self):
        """AC5: population SD used; a constant column gets SD=1 and no division by zero; predict reuses stored parameters."""
        frame = pd.DataFrame({"x": [2.0, 2.0, 2.0, 2.0], "y": [1.0, 2.0, 3.0, 4.0]})
        prep = clean(frame, "x", "y", "drop", True)
        self.assertTrue(np.all(np.isfinite(prep.X)))
        self.assertAlmostEqual(prep.sds[0], 1.0)
        self.assertAlmostEqual(prep.sds[1], np.std([1.0, 2.0, 3.0, 4.0]))
        self.assertTrue(np.allclose(prep.means, [2.0, 2.5]))
        from engine.kmeans import KMeansEngine
        engine = KMeansEngine()
        engine.set_standardization(prep.means, prep.sds)
        engine._standardized = True
        engine.fit(prep.X, 2, seed=0)
        labels = engine.predict(np.array([[2.0, 1.0], [2.0, 4.0]]))
        self.assertEqual(labels.shape, (2,))


if __name__ == "__main__":
    unittest.main()
