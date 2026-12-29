"""Oracle tests for built-in systems: zero-noise recovery and new-start simulation."""
import unittest

import numpy as np

from engine import systems
from engine.derivatives import estimate_derivatives, true_derivatives
from engine.library import build_library
from engine.model import Engine
from engine.stlsq import stlsq


def _zero_noise_fit(system, degree, threshold=0.05, window=5):
    engine = Engine()
    data = engine.load_builtin(system, 0.0)
    t, states = data["t"], data["states"]
    dxdt = true_derivatives(system, states)
    theta, names = build_library(states, degree, False, data["names"])
    xi = stlsq(theta, dxdt, threshold)
    return xi, names, data


class TestSystems(unittest.TestCase):

    def test_tc_eng_01_van_der_pol_zero_noise(self):
        """AC1: Van der Pol, noise 0, degree 3: coefficients within 2%, support exact, no extra term above 0.05."""
        xi, names, _ = _zero_noise_fit("van_der_pol", 3)
        true = systems.true_coefficients("van_der_pol", names)
        active = np.abs(true) > 0
        self.assertTrue(np.all(np.abs(xi[active] - true[active]) <= 0.02 * np.abs(true[active]) + 1e-9))
        self.assertTrue(np.all((np.abs(xi) > 0) == active))
        self.assertTrue(np.all(np.abs(xi[~active]) <= 0.05))

    def test_tc_eng_02_damped_spring_zero_noise(self):
        """AC1: damped spring, noise 0, degree 3: x'=v and v'=-4x-0.4v within 2%, support exact."""
        xi, names, _ = _zero_noise_fit("damped_spring", 3)
        true = systems.true_coefficients("damped_spring", names)
        active = np.abs(true) > 0
        self.assertTrue(np.all(np.abs(xi[active] - true[active]) <= 0.02 * np.abs(true[active]) + 1e-9))
        self.assertTrue(np.all((np.abs(xi) > 0) == active))

    def test_tc_eng_03_lorenz_zero_noise(self):
        """AC1: Lorenz, noise 0, degree 2: coefficients within 5%, support exact, no extra above 0.05."""
        xi, names, _ = _zero_noise_fit("lorenz", 2)
        true = systems.true_coefficients("lorenz", names)
        active = np.abs(true) > 0
        self.assertTrue(np.all(np.abs(xi[active] - true[active]) <= 0.05 * np.abs(true[active]) + 1e-9))
        self.assertTrue(np.all((np.abs(xi) > 0) == active))
        self.assertTrue(np.all(np.abs(xi[~active]) <= 0.05))

    def test_tc_eng_04_van_der_pol_new_starts(self):
        """AC1: found Van der Pol model from 3 new starts over 10 s: relative RMSE at most 0.05."""
        xi, names, data = _zero_noise_fit("van_der_pol", 3)
        run = {"data": data, "degree": 3, "use_trig": False, "smoothing_window": 5,
               "threshold": 0.05, "xi_raw": xi, "term_names": names,
               "val_sl": slice(0, 1)}
        errors = Engine().test_errors(run)
        self.assertEqual(len(errors), 3)
        self.assertTrue(all(e <= 0.05 for e in errors), msg=str(errors))

    def test_tc_eng_05_lorenz_new_starts(self):
        """AC1: found Lorenz model from 3 new starts over 2 s: relative RMSE at most 0.05."""
        xi, names, data = _zero_noise_fit("lorenz", 2)
        run = {"data": data, "degree": 2, "use_trig": False, "smoothing_window": 5,
               "threshold": 0.05, "xi_raw": xi, "term_names": names,
               "val_sl": slice(0, 1)}
        errors = Engine().test_errors(run)
        self.assertTrue(all(e <= 0.05 for e in errors), msg=str(errors))

    def test_tc_eng_06_derivatives_match_rhs(self):
        """AC1: derivative estimates at noise 0 match the analytic right-hand side with a small window."""
        engine = Engine()
        data = engine.load_builtin("van_der_pol", 0.0)
        est = estimate_derivatives(data["states"], data["t"], 5)
        truth = data["true_derivatives"]
        err = np.max(np.abs(est[10:-10] - truth[10:-10]))
        self.assertLess(err, 0.05)

    def test_tc_eng_07_seventy_percent_seed_recovery(self):
        """AC1 sanity: at 1% noise, true support recovered for Van der Pol and spring in at least 70% of 20 seeds."""
        engine = Engine()
        for system in ("van_der_pol", "damped_spring"):
            hits = 0
            for seed in range(20):
                data = engine.load_builtin(system, 1.0, seed=seed)
                dxdt = estimate_derivatives(data["states"], data["t"], 15)
                theta, names = build_library(data["states"], 3, False, data["names"])
                xi = stlsq(theta, dxdt, 0.05)
                true = systems.true_coefficients(system, names)
                if np.array_equal(np.abs(xi) > 0, np.abs(true) > 0):
                    hits += 1
            self.assertGreaterEqual(hits / 20.0, 0.7, msg=f"{system}: {hits}/20")

    def test_tc_eng_08_error_grows_with_noise(self):
        """AC1: coefficient error is non-decreasing on average as noise rises 0, 1, 2, 5, 10 percent."""
        engine = Engine()
        means = []
        for level in (0.0, 1.0, 2.0, 5.0, 10.0):
            errs = []
            for seed in range(5):
                data = engine.load_builtin("van_der_pol", level, seed=seed)
                dxdt = estimate_derivatives(data["states"], data["t"], 15)
                theta, names = build_library(data["states"], 3, False, data["names"])
                xi = stlsq(theta, dxdt, 0.05)
                true = systems.true_coefficients("van_der_pol", names)
                errs.append(np.linalg.norm(xi - true) / np.linalg.norm(true))
            means.append(np.mean(errs))
        self.assertTrue(all(b >= a - 0.02 for a, b in zip(means, means[1:])), msg=str(means))

    def test_tc_eng_09_determinism(self):
        """AC1: the same seed gives identical noise and fit output."""
        engine = Engine()
        a = engine.load_builtin("lorenz", 2.0, seed=3)
        b = engine.load_builtin("lorenz", 2.0, seed=3)
        self.assertTrue(np.array_equal(a["states"], b["states"]))
        fa = engine.fit(a, 2, False, 15, 0.1, 0.7)
        fb = engine.fit(b, 2, False, 15, 0.1, 0.7)
        self.assertTrue(np.array_equal(fa["xi_raw"], fb["xi_raw"]))

    def test_tc_eng_24_blow_up_flag(self):
        """AC1: simulation with a diverging model sets the diverged flag and does not return silent zeros."""
        from engine.simulate import simulate_found
        xi = np.array([[1.0]])

        def term_fn(s):
            return np.array([s[0] ** 2 * 1e3])

        _t, states, diverged = simulate_found(xi, term_fn, [1.0], (0.0, 10.0), 0.1)
        self.assertTrue(diverged)
        self.assertFalse(np.all(states == 0))


if __name__ == "__main__":
    unittest.main()
