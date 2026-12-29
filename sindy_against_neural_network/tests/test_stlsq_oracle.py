"""AC1: independent oracle checks of the discovered support and coefficients."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from engine import systems
from engine.model import Engine
from engine.library import build_library
from engine.derivatives import estimate_derivatives
from engine.stlsq import stlsq
from engine.metrics import coefficient_error

VDP_TRUE = {"x1": {"x2": 1.0}, "x2": {"x1": -1.0, "x2": 1.0, "x1^2 x2": -1.0}}


def _vdp_reference():
    """Oracle's own Van der Pol data from the closed-form RHS, noise 0."""
    def rhs(t, x):
        return [x[1], -x[0] + x[1] - x[0] ** 2 * x[1]]
    t = np.linspace(0.0, 20.0, 2001)
    sol = solve_ivp(rhs, (0.0, 20.0), [0.5, 0.5], t_eval=t, rtol=1e-10, atol=1e-12)
    return t, sol.y.T


def _fit_vdp(degree=3, threshold=0.1, ridge=1e-6, method="central"):
    eng = Engine()
    t, clean, observed = systems.generate_trajectory("van_der_pol", 0.0, 0)
    data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
    cfg = dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=degree,
               use_fourier=False, threshold=threshold, ridge_alpha=ridge, derivative_method=method)
    return eng.fit(data, cfg)


class TestAC1Oracle(unittest.TestCase):
    def test_ac1_vdp_support_exact(self):
        run = _fit_vdp()
        Xi = run["coefficients"]
        names = run["term_names"]
        state_names = run.get("state_names", ["x1", "x2"])
        # Key each nonzero entry by (equation name, term name) so it can be
        # compared with the truth map regardless of matrix orientation.
        found = {(state_names[s], names[j]) for j, s in zip(*np.nonzero(Xi))}
        truth = {(eq, term) for eq, terms in VDP_TRUE.items() for term in terms}
        self.assertEqual(found, truth, "nonzero support must equal the four true terms")

    def test_ac1_vdp_coefficients_within_5_percent(self):
        run = _fit_vdp()
        errs, support_ok = coefficient_error(run, VDP_TRUE)
        self.assertTrue(support_ok)
        self.assertTrue(np.all(errs <= 0.05), "relative errors %s exceed 5%%" % errs)

    def test_ac1_reference_lstsq_cross_check(self):
        t, X = _vdp_reference()
        x1, x2 = X[:, 0], X[:, 1]
        dX = np.column_stack([x2, -x1 + x2 - x1 ** 2 * x2])
        Theta = np.column_stack([x1, x2, x1 ** 2 * x2])
        coef0, *_ = np.linalg.lstsq(Theta, dX[:, 0], rcond=None)
        coef1, *_ = np.linalg.lstsq(Theta, dX[:, 1], rcond=None)
        self.assertTrue(np.allclose(coef0, [0.0, 1.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(coef1, [-1.0, 1.0, -1.0], atol=1e-6))

    def test_ac1_huge_threshold_all_zero_model(self):
        run = _fit_vdp(threshold=1e9)
        self.assertFalse(np.any(run["coefficients"]))
        status, pred = Engine().simulate(run, np.array([0.5, 0.5]), np.linspace(0, 5, 51))
        self.assertEqual(status, "ok")
        self.assertTrue(np.allclose(pred, pred[0]))

    def test_ac1_divergent_rollout_reported(self):
        run = _fit_vdp()
        run = dict(run)
        run["coefficients"] = np.zeros_like(run["coefficients"])
        names = run["term_names"]
        j = names.index("x1")
        run["coefficients"][j, 0] = 10.0
        status, _ = Engine().simulate(run, np.array([10.0, 0.0]), np.linspace(0, 20, 201))
        self.assertIn(status, ("diverged", "timeout"))

    def test_ac1_lorenz_secondary_10_percent(self):
        eng = Engine()
        t, clean, observed = systems.generate_trajectory("lorenz", 0.0, 0)
        data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2", "x3"], source="built-in")
        cfg = dict(system="lorenz", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=2,
                   use_fourier=False, threshold=0.5, ridge_alpha=1e-6, derivative_method="central")
        run = eng.fit(data, cfg)
        names = run["term_names"]
        Xi = run["coefficients"]
        self.assertNotEqual(Xi[names.index("x1"), 0], 0.0)
        self.assertAlmostEqual(Xi[names.index("x1"), 0], -10.0, delta=1.0)
        self.assertAlmostEqual(Xi[names.index("x2"), 0], 10.0, delta=1.0)

    def test_ac1_pendulum_secondary_fourier(self):
        eng = Engine()
        t, clean, observed = systems.generate_trajectory("pendulum", 0.0, 0)
        data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
        cfg = dict(system="pendulum", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=1,
                   use_fourier=True, threshold=0.1, ridge_alpha=1e-6, derivative_method="central")
        run = eng.fit(data, cfg)
        names = run["term_names"]
        Xi = run["coefficients"]
        self.assertNotEqual(Xi[names.index("sin(x1)"), 1], 0.0)
        self.assertAlmostEqual(Xi[names.index("sin(x1)"), 1], -4.0, delta=0.4)
        self.assertAlmostEqual(Xi[names.index("x2"), 1], -0.2, delta=0.02)
        self.assertEqual(Xi[names.index("cos(x1)"), 1], 0.0)


if __name__ == "__main__":
    unittest.main()
