"""AC4: missing strategies, standardization, inf handling and sampling."""
import unittest

import numpy as np
import pandas as pd

from engine.prepare import missing_options, clean, MAX_ROWS


def fixture():
    return pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0, np.inf, 6.0],
                         "y": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]})


class TestPrepare(unittest.TestCase):
    def test_tc_eng_04_missing_options_counts(self):
        """AC4: rows affected for each strategy match hand count (rows 1,2,4 affected)."""
        opts = missing_options(fixture(), "x", "y")
        self.assertEqual(opts["drop"], 3)
        self.assertEqual(opts["mean"], 3)
        self.assertEqual(opts["median"], 3)

    def test_tc_eng_05_clean_drop_and_fill(self):
        """AC4: drop removes affected rows; mean fill keeps all rows; inf is missing."""
        dropped = clean(fixture(), "x", "y", "drop", False)
        self.assertEqual(dropped.X.shape[0], 3)
        filled = clean(fixture(), "x", "y", "mean", False)
        self.assertEqual(filled.X.shape[0], 6)
        self.assertTrue(np.all(np.isfinite(filled.X)))
        self.assertAlmostEqual(filled.X[1, 0], np.mean([1.0, 3.0, 4.0, 6.0]))

    def test_tc_eng_06_too_few_rows_and_all_missing(self):
        """AC4: no usable rows or an all-missing chosen column gives a visible error."""
        frame = pd.DataFrame({"x": [np.nan, np.nan], "y": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            clean(frame, "x", "y", "drop", False)

    def test_tc_eng_07_standardization_constant_column(self):
        """AC5: population SD used; constant column gets SD=1 with no division by zero."""
        frame = pd.DataFrame({"x": [2.0, 2.0, 2.0, 2.0], "y": [1.0, 2.0, 3.0, 4.0]})
        prep = clean(frame, "x", "y", "drop", True)
        self.assertTrue(np.all(np.isfinite(prep.X)))
        self.assertAlmostEqual(prep.sds[0], 1.0)
        self.assertAlmostEqual(prep.sds[1], np.std([1.0, 2.0, 3.0, 4.0]))
        self.assertTrue(np.allclose(prep.means, [2.0, 2.5]))

    def test_tc_eng_14_sampling_fixed_seed(self):
        """AC6: above 5000 rows a fixed-seed sample of 5000 is used and flagged."""
        n = MAX_ROWS + 500
        rng = np.random.default_rng(1)
        frame = pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n)})
        a = clean(frame, "x", "y", "drop", False)
        b = clean(frame, "x", "y", "drop", False)
        self.assertTrue(a.sampled)
        self.assertEqual(a.X.shape[0], MAX_ROWS)
        self.assertTrue(np.array_equal(a.row_ids, b.row_ids))


if __name__ == "__main__":
    unittest.main()
