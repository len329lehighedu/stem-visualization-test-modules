"""AC2 tests: counts sum to 2000 on the threshold grid; edge thresholds do not crash."""
import unittest

import numpy as np

from engine import Engine

ENGINE = Engine(42)


class TestThresholdCounts(unittest.TestCase):
    def test_t_e03_grid_counts_sum(self):
        """AC2: T-E03 approved plus refused equals 2000 on the 0.01-0.99 grid."""
        w = ENGINE.fitted
        for t in np.round(np.arange(1, 100) / 100, 2):
            c = ENGINE.confusion(w, t)
            self.assertEqual(c["approved"] + c["refused"], 2000)

    def test_t_e04_nobody_refused_no_crash(self):
        """AC2: T-E04 threshold so high nobody is refused gives precision None."""
        c = ENGINE.confusion(ENGINE.fitted, 0.999)
        self.assertIsNone(c["precision"])
        self.assertEqual(c["approved"], 2000)

    def test_t_u04_extreme_thresholds(self):
        """AC2: T-U04 thresholds 0.01 and 0.99 still sum to 2000."""
        for t in (0.01, 0.99):
            c = ENGINE.confusion(ENGINE.fitted, t)
            self.assertEqual(c["approved"] + c["refused"], 2000)


if __name__ == "__main__":
    unittest.main()
