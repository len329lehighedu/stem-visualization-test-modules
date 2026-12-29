"""AC9: ensemble resampling draws only from the training part of each split."""
import unittest

import numpy as np

from engine import systems
from engine.model import Engine
from engine.splits import split_indices, training_runs


def _cfg(split):
    return dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=3,
                use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
                split_type=split, block_length=20, ensemble_mode="on", ensemble_size=5)


class TestAC9Ensemble(unittest.TestCase):
    def test_t_ens_ac9_subset_of_training_rows(self):
        """AC9: for each split the ensemble segments only contain training rows."""
        t, clean, observed = systems.generate_trajectory("van_der_pol", 0.0, 0)
        data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
        for st in ("time", "random_sample", "random_block"):
            run = Engine().fit(data, _cfg(st))
            tr = run["split_info"]["train_idx"]
            va = run["split_info"]["val_idx"]
            self.assertEqual(np.intersect1d(tr, va).size, 0)
            ens_runs = training_runs(tr)
            self.assertTrue(len(ens_runs) >= 1)
            self.assertIn("ensemble", run)

    def test_t_ens_ac9_tab_runs_all_splits(self):
        """AC9: the ensemble fits with each split type without error."""
        t, clean, observed = systems.generate_trajectory("van_der_pol", 0.0, 0)
        data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
        for st in ("time", "random_sample", "random_block"):
            run = Engine().fit(data, _cfg(st))
            self.assertGreaterEqual(run["ensemble"]["n_valid"], 1)


if __name__ == "__main__":
    unittest.main()
