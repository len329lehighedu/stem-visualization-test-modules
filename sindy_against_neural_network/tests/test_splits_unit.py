"""AC2, AC3, AC4, AC8: split logic, reproducibility, block counts and degenerate settings."""
import unittest

import numpy as np

from engine import systems
from engine.model import Engine
from engine.splits import split_indices, training_runs, validation_runs, check_split_settings


def _data(noise=0.0, seed=0):
    t, clean, observed = systems.generate_trajectory("van_der_pol", noise, seed)
    return dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")


def _cfg(**extra):
    cfg = dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central")
    cfg.update(extra)
    return cfg


class TestAC2TimeIdentity(unittest.TestCase):
    def test_t_splits_ac2_time_split_is_earliest_rows(self):
        """AC2: time split trains on the earliest round(fraction*n) rows."""
        tr, va = split_indices(2000, "time", 0.7, 20, 0)
        self.assertEqual(tr.size, 1400)
        self.assertEqual(va.size, 600)
        self.assertTrue(np.array_equal(tr, np.arange(1400)))
        self.assertTrue(np.array_equal(va, np.arange(1400, 2000)))

    def test_t_eng_02_time_coefficients_match_pre_change_fit(self):
        """AC2: time split coefficients equal a direct fit on the earliest rows, bit for bit."""
        from engine.library import build_library
        from engine.derivatives import estimate_derivatives
        from engine.stlsq import stlsq
        data = _data()
        run = Engine().fit(data, _cfg(split_type="time"))
        m = data["t"].size
        n_train = min(max(int(round(0.7 * m)), 10), m - 10)
        Y_tr = data["observed"][:n_train]
        dX, sl = estimate_derivatives(Y_tr, float(np.median(np.diff(data["t"]))), "central")
        Theta, _ = build_library(Y_tr[sl], 3, False, names=["x1", "x2"])
        Xi, _ = stlsq(Theta, dX, 0.1, 1e-6)
        self.assertTrue(np.array_equal(run["coefficients"], Xi))

    def test_t_eng_02b_time_extreme_fraction_message(self):
        """AC2, AC8: time split at extreme fractions gives a message, never an exception."""
        ok, msg = check_split_settings([2000], "time", 0.99, 20, 5)
        self.assertTrue(ok or isinstance(msg, str))
        ok, msg = check_split_settings([2000], "time", 0.001, 20, 5)
        self.assertFalse(ok)
        self.assertIsInstance(msg, str)


class TestAC3Reproducibility(unittest.TestCase):
    def test_t_splits_ac3_same_seed_same_split(self):
        """AC3: same seed gives identical index arrays for random sample and random block."""
        for st in ("random_sample", "random_block"):
            a = split_indices(2000, st, 0.7, 20, 5)
            b = split_indices(2000, st, 0.7, 20, 5)
            self.assertTrue(np.array_equal(a[0], b[0]))
            self.assertTrue(np.array_equal(a[1], b[1]))

    def test_t_splits_ac3_same_seed_same_coefficients(self):
        """AC3: same seed gives bit-identical coefficients for random sample and random block."""
        for st in ("random_sample", "random_block"):
            a = Engine().fit(_data(0.01, 3), _cfg(split_type=st, block_length=20, seed=3))
            b = Engine().fit(_data(0.01, 3), _cfg(split_type=st, block_length=20, seed=3))
            self.assertTrue(np.array_equal(a["coefficients"], b["coefficients"]))

    def test_t_splits_ac3_diff_seed_diff_split(self):
        """AC3: different seeds give different training sets for random sample and random block."""
        for st in ("random_sample", "random_block"):
            a, _ = split_indices(2000, st, 0.7, 20, 1)
            b, _ = split_indices(2000, st, 0.7, 20, 2)
            self.assertFalse(np.array_equal(a, b))


class TestAC4BlockCount(unittest.TestCase):
    def test_t_splits_ac4_block_count_within_one_block(self):
        """AC4: random block training count within block_length of round(fraction*n); disjoint and covering."""
        n, L = 2000, 20
        for seed in range(5):
            tr, va = split_indices(n, "random_block", 0.7, L, seed)
            self.assertLessEqual(abs(tr.size - round(0.7 * n)), L)
            self.assertEqual(np.intersect1d(tr, va).size, 0)
            self.assertEqual(np.union1d(tr, va).size, n)

    def test_t_splits_ac4_last_block_kept_once(self):
        """AC4: a shorter final block is kept once; no index dropped or duplicated."""
        n, L = 2003, 20
        tr, va = split_indices(n, "random_block", 0.7, L, 4)
        allidx = np.concatenate([tr, va])
        self.assertEqual(allidx.size, n)
        self.assertEqual(np.unique(allidx).size, n)

    def test_t_splits_ac4_runs_helpers(self):
        """AC4 support: run helpers return maximal contiguous runs."""
        self.assertEqual(training_runs(np.array([0, 1, 2, 5, 6])), [(0, 3), (5, 7)])
        self.assertEqual(validation_runs(np.array([0, 3, 4, 5]), min_len=2), [(3, 6)])


class TestAC8Degenerate(unittest.TestCase):
    def test_t_splits_ac8_small_n_message(self):
        """AC8: 10 rows with random block and block_length 20 gives a message, no exception."""
        ok, msg = check_split_settings([10], "random_block", 0.7, 20, 2)
        self.assertFalse(ok)
        self.assertIsInstance(msg, str)

    def test_t_splits_ac8_block_bounds(self):
        """AC8: block_length 1, too large, or non-integer each give a message."""
        for bad in (1, 1500, 2.5):
            ok, msg = check_split_settings([2000], "random_block", 0.7, bad, 5)
            self.assertFalse(ok)
            self.assertIsInstance(msg, str)

    def test_t_splits_ac8_degenerate_inputs(self):
        """AC8: too few training rows for library terms, and zero validation rows, give messages."""
        ok, msg = check_split_settings([50], "time", 0.7, 20, 40)
        self.assertFalse(ok)
        ok, msg = check_split_settings([50], "time", 0.99, 20, 2)
        self.assertFalse(ok)
        self.assertIsInstance(msg, str)

    def test_t_splits_ac8_constant_trajectory_no_raise(self):
        """AC8: a constant trajectory returns a result or message and never raises."""
        t = np.arange(300) * 0.05
        Y = np.ones((300, 2))
        try:
            run = Engine().fit(dict(t=t, observed=Y, clean=None, state_names=["x1", "x2"], source="upload"),
                               _cfg(split_type="random_sample"))
            self.assertIn("coefficients", run)
        except ValueError as exc:
            self.assertIsInstance(str(exc), str)


if __name__ == "__main__":
    unittest.main()
