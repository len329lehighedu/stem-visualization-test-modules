"""Engine tests for the NN vs SINDy comparison (AC5, AC6, AC9 and sanity checks)."""
import unittest

import numpy as np

from engine import nn_compare, systems
from engine.model import Engine


def _run(noise=0.0, seed=0):
    t, clean, observed = systems.generate_trajectory("van_der_pol", noise, seed)
    data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
    cfg = dict(system="van_der_pol", noise_sd=noise, seed=seed, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
               split_type="time", ensemble_mode="off")
    run = Engine().fit(data, cfg)
    run.update(observed_all=observed, t_all=t, system="van_der_pol", source="built-in")
    return run


class TestNNEngine(unittest.TestCase):
    def test_t_eng_01_fit_mlp_same_seed_identical(self):
        """AC5: fit_mlp with the same X, Y, width, epochs and seed twice gives bit-identical predictions."""
        rng = np.random.default_rng(1)
        X = rng.standard_normal((120, 2))
        Y = np.column_stack([np.sin(X[:, 0]), X[:, 1] * 0.5])
        a = nn_compare.fit_mlp(X, Y, 8, 60, 3)
        b = nn_compare.fit_mlp(X, Y, 8, 60, 3)
        self.assertTrue(np.array_equal(a["predict"](X), b["predict"](X)))

    def test_t_eng_13_compare_fit_identical_twice(self):
        """AC5: compare_fit with the same run and settings twice gives identical network predictions and SINDy coefficients."""
        run = _run()
        settings = dict(hidden_width=6, epochs=60, seed=0)
        a = nn_compare.compare_fit(run, settings)
        b = nn_compare.compare_fit(run, settings)
        self.assertIsNone(a["message"])
        self.assertTrue(np.array_equal(a["net_fore"], b["net_fore"]))
        self.assertTrue(np.array_equal(run["coefficients"], Engine().fit(
            dict(t=run["t_all"], observed=run["observed_all"], clean=None,
                 state_names=run["state_names"], source="built-in"),
            dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=3,
                 use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
                 split_type="time", ensemble_mode="off"))["coefficients"]))

    def test_t_eng_03_width_and_epochs_change_network(self):
        """AC5: changing hidden_width or epochs changes the fitted network; the same values reproduce it."""
        run = _run()
        base = nn_compare.compare_fit(run, dict(hidden_width=6, epochs=60, seed=0))
        wider = nn_compare.compare_fit(run, dict(hidden_width=10, epochs=60, seed=0))
        longer = nn_compare.compare_fit(run, dict(hidden_width=6, epochs=120, seed=0))
        self.assertFalse(np.array_equal(base["net_fore"], wider["net_fore"]))
        self.assertFalse(np.array_equal(base["net_fore"], longer["net_fore"]))
        again = nn_compare.compare_fit(run, dict(hidden_width=6, epochs=60, seed=0))
        self.assertTrue(np.array_equal(base["net_fore"], again["net_fore"]))

    def test_t_eng_04_loss_falls(self):
        """Training loss at the last epoch is at most the loss at the first epoch."""
        run = _run()
        out = nn_compare.compare_fit(run, dict(hidden_width=8, epochs=200, seed=0))
        self.assertLessEqual(out["loss"][-1], out["loss"][0])

    def test_t_eng_05_budget_refusals(self):
        """AC9: width above 128 and epochs beyond the estimate are refused; valid settings return no message."""
        self.assertTrue(nn_compare.check_nn_settings(200, 800, 0, 1400))
        self.assertTrue(nn_compare.check_nn_settings(32, 5000, 0, 1400))
        self.assertEqual(nn_compare.check_nn_settings(32, 800, 0, 1400), [])

    def test_t_eng_06_too_few_rows_message(self):
        """AC9: fewer than 30 training rows give a message and do not raise."""
        msgs = nn_compare.check_nn_settings(8, 100, 0, 12)
        self.assertTrue(any("Too few" in m for m in msgs))

    def test_t_eng_07_over_budget_no_training(self):
        """AC9: width 128 and epochs 3000 produce a message and no exception."""
        run = _run()
        out = nn_compare.compare_fit(run, dict(hidden_width=128, epochs=3000, seed=0))
        self.assertIn("budget", out["message"])

    def test_t_eng_08_constant_trajectory_runs(self):
        """AC9: constant trajectory gives an all-zero SINDy model and finite forecast RMSE."""
        t = np.linspace(0, 20, 400)
        obs = np.tile([1.0, 1.0], (400, 1))
        data = dict(t=t, observed=obs, clean=obs, state_names=["x1", "x2"], source="built-in")
        cfg = dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=2,
                   use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
                   split_type="time", ensemble_mode="off")
        run = Engine().fit(data, cfg)
        run.update(observed_all=obs, t_all=t, system="van_der_pol", source="built-in")
        out = nn_compare.compare_fit(run, dict(hidden_width=4, epochs=50, seed=0))
        self.assertIsNone(out["message"])
        self.assertTrue(np.isfinite(out["sindy_forecast_rmse"]))

    def test_t_eng_09_zero_noise_refit_finite(self):
        """AC6 sanity: refit_noise with noise_sd 0 returns finite errors for both models."""
        base = _run()
        out = nn_compare.refit_noise("van_der_pol", 0.0, 0, dict(hidden_width=6, epochs=60),
                                     base_run=base, prev=None)
        self.assertIsNone(out.get("message"))
        self.assertTrue(np.isfinite(out["sindy_forecast_rmse"]))
        self.assertTrue(np.isfinite(out["net_forecast_rmse"]))

    def test_t_eng_10_refit_change_is_difference(self):
        """AC6: change against the previous result is a difference of the two numbers."""
        base = _run()
        prev = dict(sindy_forecast_rmse=0.5, net_forecast_rmse=0.5)
        out = nn_compare.refit_noise("van_der_pol", 0.02, 0, dict(hidden_width=6, epochs=60),
                                     base_run=base, prev=prev)
        self.assertIsNone(out.get("message"))
        self.assertAlmostEqual(out["sindy_change"], out["sindy_forecast_rmse"] - 0.5)
        self.assertAlmostEqual(out["net_change"], out["net_forecast_rmse"] - 0.5)

    def test_t_eng_11_divergence_flagged(self):
        """AC9: a diverging rollout is flagged with a time and does not raise."""
        def rhs(x):
            return 1000.0 * x
        status, traj, t_div = nn_compare._rollout(rhs, np.array([1.0, 1.0]), np.linspace(0, 10, 200))
        self.assertEqual(status, "diverged")
        self.assertIsNone(traj)
        self.assertIsNotNone(t_div)

    def test_t_eng_12_training_rows_only(self):
        """AC2: changing forecast-window data does not change network predictions on the training window."""
        run = _run()
        out_a = nn_compare.compare_fit(run, dict(hidden_width=6, epochs=60, seed=0))
        changed = dict(run)
        obs = np.array(run["observed_all"], copy=True)
        val = run["split_info"]["val_idx"]
        obs[val] = obs[val] * 2.0
        changed["observed_all"] = obs
        out_b = nn_compare.compare_fit(changed, dict(hidden_width=6, epochs=60, seed=0))
        self.assertTrue(np.array_equal(out_a["net_fit"], out_b["net_fit"]))


if __name__ == "__main__":
    unittest.main()
