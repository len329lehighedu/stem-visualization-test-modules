"""AC1 off-mode identity, AC2 same-seed bit-identity, AC5 invalid settings and degenerate data."""
import unittest

import numpy as np

from engine import systems
from engine.model import Engine
from engine.ensemble import fit_ensemble, member_seeds, member_rows
from engine.library import build_library
from engine.derivatives import estimate_derivatives
from engine.stlsq import stlsq


def _vdp_data(noise=0.0, seed=0):
    t, clean, observed = systems.generate_trajectory("van_der_pol", noise, seed)
    return dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")


def _cfg(**extra):
    cfg = dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central")
    cfg.update(extra)
    return cfg


def _segments(data, cfg):
    Y_tr = data["observed"][:int(round(cfg["train_fraction"] * data["t"].size))]
    dt = float(np.median(np.diff(data["t"])))
    dX, sl = estimate_derivatives(Y_tr, dt, cfg["derivative_method"])
    X = Y_tr[sl]
    Theta, names = build_library(X, cfg["poly_degree"], cfg["use_fourier"], names=data["state_names"])
    return [(Theta, dX)], names


class TestAC1OffMode(unittest.TestCase):
    def test_ac1_off_mode_has_no_ensemble_fields(self):
        run = Engine().fit(_vdp_data(), _cfg(ensemble_mode="off"))
        self.assertNotIn("ensemble", run)

    def test_ac1_off_mode_identical_to_default(self):
        a = Engine().fit(_vdp_data(), _cfg())
        b = Engine().fit(_vdp_data(), _cfg(ensemble_mode="off"))
        self.assertTrue(np.array_equal(a["coefficients"], b["coefficients"]))

    def test_ac1_off_mode_matches_direct_stlsq(self):
        data, cfg = _vdp_data(), _cfg()
        run = Engine().fit(data, cfg)
        segs, names = _segments(data, cfg)
        Theta, dX = segs[0]
        Xi, _ = stlsq(Theta, dX, cfg["threshold"], cfg["ridge_alpha"])
        self.assertTrue(np.array_equal(run["coefficients"], Xi))


class TestAC2Ensemble(unittest.TestCase):
    def test_ac2_same_seed_bit_identical(self):
        cfg = _cfg(ensemble_mode="on", ensemble_size=10)
        a = Engine().fit(_vdp_data(0.01, 3), cfg)["ensemble"]
        b = Engine().fit(_vdp_data(0.01, 3), cfg)["ensemble"]
        self.assertTrue(np.array_equal(a["inclusion"], b["inclusion"]))
        self.assertTrue(np.array_equal(a["median_coef"], b["median_coef"]))
        self.assertTrue(np.array_equal(a["p05_coef"], b["p05_coef"]))
        self.assertTrue(np.array_equal(a["p95_coef"], b["p95_coef"]))

    def test_ac2_member_seeds_repeatable(self):
        self.assertEqual(member_seeds(5, 8), member_seeds(5, 8))
        self.assertNotEqual(member_seeds(5, 8), member_seeds(6, 8))

    def test_ac2_ensemble_does_not_change_single_fit(self):
        off = Engine().fit(_vdp_data(0.01, 2), _cfg())
        on = Engine().fit(_vdp_data(0.01, 2), _cfg(ensemble_mode="on", ensemble_size=5))
        self.assertTrue(np.array_equal(off["coefficients"], on["coefficients"]))


class TestAC5Invalid(unittest.TestCase):
    def test_ac5_size_below_range_raises_message(self):
        data, cfg = _vdp_data(), _cfg()
        segs, names = _segments(data, cfg)
        with self.assertRaises(ValueError) as ctx:
            fit_ensemble(segs, names, 0.1, 1e-6, 4, 0, 10)
        self.assertIn("between 5 and 100", str(ctx.exception))

    def test_ac5_size_above_range_raises_message(self):
        data, cfg = _vdp_data(), _cfg()
        segs, names = _segments(data, cfg)
        with self.assertRaises(ValueError):
            fit_ensemble(segs, names, 0.1, 1e-6, 101, 0, 10)

    def test_ac5_zero_valid_members_message(self):
        data, cfg = _vdp_data(), _cfg()
        segs, names = _segments(data, cfg)
        with self.assertRaises(ValueError) as ctx:
            fit_ensemble(segs, names, 0.1, 1e-6, 5, 0, 10 ** 9)
        self.assertIn("no valid ensemble member", str(ctx.exception))

    def test_ac5_engine_reports_invalid_size_in_fit(self):
        with self.assertRaises(ValueError):
            Engine().fit(_vdp_data(), _cfg(ensemble_mode="on", ensemble_size=2))


class TestDegenerate(unittest.TestCase):
    def test_all_zero_data_gives_zero_inclusion(self):
        n = 300
        t = np.arange(n) * 0.05
        Y = np.zeros((n, 2))
        dt = float(np.median(np.diff(t)))
        dX, sl = estimate_derivatives(Y[:210], dt, "central")
        X = Y[:210][sl]
        Theta, names = build_library(X, 2, False, names=["x1", "x2"])
        res = fit_ensemble([(Theta, dX)], names, 0.1, 1e-6, 5, 0, 10)
        self.assertTrue(np.all(res["inclusion"] == 0.0))


class TestBudget(unittest.TestCase):
    def test_b5_and_b100_run(self):
        data, cfg = _vdp_data(), _cfg()
        segs, names = _segments(data, cfg)
        r5 = fit_ensemble(segs, names, 0.1, 1e-6, 5, 0, 10)
        self.assertEqual(r5["n_size"], 5)
        r100 = fit_ensemble(segs, names, 0.1, 1e-6, 100, 0, 10)
        self.assertEqual(r100["n_valid"], 100)


class TestBlockFallback(unittest.TestCase):
    def test_block_mode_stays_within_segment(self):
        Th = np.arange(200.0).reshape(100, 2)
        dX = np.zeros((100, 1))
        rng = np.random.default_rng(1)
        Theta, out = member_rows([(Th, dX)], rng, 10, 0.05)
        self.assertEqual(Theta.shape[1], 2)
        self.assertGreaterEqual(Theta.shape[0], 10)


if __name__ == "__main__":
    unittest.main()
