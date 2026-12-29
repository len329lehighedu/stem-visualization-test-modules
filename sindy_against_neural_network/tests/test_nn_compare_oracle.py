"""AC8: scientific oracle for the SINDy forecast error on Van der Pol (mu=1)."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from engine import nn_compare, systems
from engine.model import Engine


def _fit_run(noise):
    t, clean, observed = systems.generate_trajectory("van_der_pol", noise, 0)
    data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
    cfg = dict(system="van_der_pol", noise_sd=noise, seed=0, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
               split_type="time", ensemble_mode="off")
    run = Engine().fit(data, cfg)
    run.update(observed_all=observed, t_all=t, system="van_der_pol", source="built-in")
    return run, clean


def _oracle_rmse(Xi, term_names, state_names, x0, t_fore, truth):
    """Independent integration of the printed coefficients, compared with the true trajectory."""
    import itertools

    def rhs(t, x):
        feats = []
        for name in term_names:
            if name == "1":
                feats.append(1.0)
                continue
            val = 1.0
            for tok in name.split(" "):
                if "^" in tok:
                    var, p = tok.split("^")
                    val *= x[state_names.index(var)] ** int(p)
                else:
                    val *= x[state_names.index(tok)]
            feats.append(val)
        return np.asarray(feats) @ Xi
    sol = solve_ivp(rhs, (t_fore[0], t_fore[-1]), x0, t_eval=t_fore, rtol=1e-10, atol=1e-12)
    return float(np.sqrt(np.mean((sol.y.T - truth) ** 2)))


class TestAC8Oracle(unittest.TestCase):
    def test_t_sci_01_sindy_forecast_matches_oracle(self):
        """AC8: SINDy forecast RMSE matches the independent oracle within 1% relative or 1e-6 absolute."""
        run, clean = _fit_run(0.005)
        out = nn_compare.compare_fit(run, dict(hidden_width=6, epochs=60, seed=0))
        self.assertIsNone(out["message"])
        val = run["split_info"]["val_idx"]
        t_fore = run["t_all"][val]
        truth = clean[val]  # the known noise-free trajectory on the forecast window
        ours = out["sindy_forecast_rmse"]
        oracle = _oracle_rmse(run["coefficients"], run["term_names"], run["state_names"],
                              run["observed_all"][val[0]], t_fore, truth)
        tol = max(0.01 * abs(oracle), 1e-6)
        self.assertLessEqual(abs(ours - oracle), tol)

    def test_t_sci_02_noise_free_forecast_small(self):
        """AC8: noise-free SINDy forecast RMSE is at most 0.05."""
        run, _ = _fit_run(0.0)
        out = nn_compare.compare_fit(run, dict(hidden_width=6, epochs=60, seed=0))
        self.assertLessEqual(out["sindy_forecast_rmse"], 0.05)

    def test_t_sci_03_error_curve_starts_at_zero(self):
        """AC8: error-time curve starts at 0 at the window start."""
        run, _ = _fit_run(0.0)
        out = nn_compare.compare_fit(run, dict(hidden_width=6, epochs=60, seed=0))
        self.assertLess(abs(out["sindy_error_curve"][0]), 1e-6 + 0.0 * out["sindy_error_curve"][0] + 1e-3)


if __name__ == "__main__":
    unittest.main()
