"""AC9: best epoch is the argmin of validation loss; overfit gap in at least 7 of 10 seeds."""
import unittest

import numpy as np

from engine import data
from engine.train import TrainRun, train_chunk, best_epoch


class TestOverfit(unittest.TestCase):
    def test_tc_s3_best_epoch_is_first_argmin(self):
        """AC9: best epoch equals the first argmin of val loss and lies in range, including ties."""
        ds = data.make_dataset("moons", 0.2, 80, 0.5, seed=1)
        run = train_chunk(TrainRun(ds, 4, 0.3, 300, seed=1), 300)
        b = best_epoch(run)
        vals = np.asarray(run.history["val_loss"])
        self.assertEqual(b, int(np.flatnonzero(vals == vals.min())[0]))
        self.assertTrue(0 <= b <= run.epoch)
        tied = TrainRun(ds, 4, 0.3, 10, seed=1)
        tied.history["val_loss"] = [0.5, 0.2, 0.2, 0.3]
        self.assertEqual(best_epoch(tied), 1)

    def test_tc_s2_overfit_gap_in_most_seeds(self):
        """AC9 oracle 5: noise 0.4, n=60, H=25 overfit gap at least 5% in at least 7 of 10 seeds."""
        hits = 0
        for seed in range(10):
            ds = data.make_dataset("moons", 0.4, 60, 0.5, seed=seed)
            run = train_chunk(TrainRun(ds, 25, 0.3, 3000, seed=seed), 3000)
            b = best_epoch(run)
            vals = run.history["val_loss"]
            if vals[-1] >= 1.05 * vals[b] and b < run.epoch:
                hits += 1
        self.assertGreaterEqual(hits, 7)


if __name__ == "__main__":
    unittest.main()
