"""Engine-level tests: AC7 agreement on noise-free data, AC6 timeline counts at n=2000."""
import unittest

import numpy as np

from engine import systems
from engine.model import Engine
from engine.splits import split_indices


class TestCompareAgreement(unittest.TestCase):
    def test_t_ac7_compare_same_no_disagreement_message(self):
        """AC7: on noise-free Van der Pol the three splits agree on support and errors; no message."""
        t, clean, observed = systems.generate_trajectory("van_der_pol", 0.0, 0)
        data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
        cfg = dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=3,
                   use_fourier=False, threshold=0.1, ridge_alpha=1e-6,
                   derivative_method="central", block_length=20, ensemble_mode="off")
        res = Engine().compare_splits(data, cfg)
        self.assertIsNone(res["message"])
        self.assertEqual(set(res["results"].keys()), {"time", "random_sample", "random_block"})


class TestTimelineCounts(unittest.TestCase):
    def test_t_mag_timeline_counts_n2000_time_split(self):
        """AC6 magnitude: n=2000, fraction 0.7, time split gives 1400 train and 600 validation rows."""
        tr, va = split_indices(2000, "time", 0.7, 20, 0)
        self.assertEqual(tr.size, 1400)
        self.assertEqual(va.size, 600)
        self.assertLessEqual(abs(tr.size - 1400), 0.2 * 1400)
        self.assertLessEqual(abs(va.size - 600), 0.2 * 600)
        self.assertAlmostEqual(tr.size / 2000, 0.7, delta=0.01)

    def test_t_mag_timeline_counts_after_fit(self):
        """AC6 magnitude: a fit on 2000 rows stores 1400 train and 600 validation indices."""
        t = np.arange(2000) * 0.02
        Y = np.column_stack([np.sin(t), np.cos(t)])
        data = dict(t=t, observed=Y, clean=None, state_names=["x1", "x2"], source="upload")
        cfg = dict(system="upload", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=2,
                   use_fourier=False, threshold=0.1, ridge_alpha=1e-6,
                   derivative_method="central", split_type="time", block_length=20,
                   ensemble_mode="off")
        run = Engine().fit(data, cfg)
        self.assertEqual(run["split_info"]["train_idx"].size, 1400)
        self.assertEqual(run["split_info"]["val_idx"].size, 600)


if __name__ == "__main__":
    unittest.main()
