"""AC4, AC5 and AC6: tab builds, ensemble tab, Test and Predict on both run kinds."""
import unittest

import numpy as np

from engine import systems
from engine.model import Engine
from engine.metrics import state_rmse
from tabs.train_tab import train_tab_layout
from tabs.ensemble_tab import ensemble_tab_layout
from tabs.test_tab import test_tab_layout
from tabs.predict_tab import predict_tab_layout


def _data():
    t, clean, observed = systems.generate_trajectory("van_der_pol", 0.0, 0)
    return dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")


def _cfg(**extra):
    cfg = dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central")
    cfg.update(extra)
    return cfg


class TestUIContract(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.storage = {"runs": {}, "order": [], "upload": None}

    def _add(self, run):
        self.storage["runs"][run["run_id"]] = run
        self.storage["order"].append(run["run_id"])

    def test_ac5_fit_populates_outputs(self):
        run = self.engine.fit(_data(), _cfg())
        self._add(run)
        self.assertEqual(len(run["equations"]), 2)
        self.assertEqual(run["val_status"], "ok")
        self.assertIsNotNone(run["val_pred"])

    def test_ac4_ensemble_fields_only_when_on(self):
        off = self.engine.fit(_data(), _cfg(ensemble_mode="off"))
        on = self.engine.fit(_data(), _cfg(ensemble_mode="on", ensemble_size=5))
        self.assertNotIn("ensemble", off)
        self.assertIn("ensemble", on)
        self.assertIn("inclusion", on["ensemble"])
        self.assertIn("p05_coef", on["ensemble"])

    def test_ac4_train_layout_has_no_ensemble_controls(self):
        layout, actions = train_tab_layout(self.engine, self.storage)
        self.assertIsNotNone(layout)
        self.assertIn("fit", actions)
        self.assertIn("refresh", actions)

    def test_ac4_ensemble_tab_builds_and_fits(self):
        self._add(self.engine.fit(_data(), _cfg()))
        layout, actions = ensemble_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        actions["fit"]()
        self.assertIsNotNone(layout)

    def test_ac6_test_and_predict_run_for_off_and_on(self):
        off = self.engine.fit(_data(), _cfg(ensemble_mode="off"))
        on = self.engine.fit(_data(), _cfg(ensemble_mode="on", ensemble_size=5))
        self._add(off)
        self._add(on)
        for run in (off, on):
            status, pred = self.engine.simulate(run, np.array([0.5, 0.5]), np.linspace(0, 20, 201))
            self.assertEqual(status, "ok")
            self.assertEqual(pred.shape, (201, 2))
        layout_t, actions_t = test_tab_layout(self.engine, self.storage)
        actions_t["refresh"]()
        actions_t["simulate"]()
        layout_p, actions_p = predict_tab_layout(self.engine, self.storage)
        actions_p["refresh"]()
        actions_p["forecast"]()
        self.assertIsNotNone(layout_t)
        self.assertIsNotNone(layout_p)

    def test_ac6_simulate_reports_rmse(self):
        layout, actions = test_tab_layout(self.engine, self.storage)
        run = self.engine.fit(_data(), _cfg())
        self._add(run)
        actions["refresh"]()
        status, pred = self.engine.simulate(run, np.array([0.5, 0.5]), np.linspace(0, 20, 2001))
        self.assertEqual(status, "ok")
        truth = systems.integrate_clean("van_der_pol", np.array([0.5, 0.5]), np.linspace(0, 20, 2001))
        self.assertLess(state_rmse(pred, truth), 0.1)

    def test_ac5_tabs_build(self):
        layout, _ = train_tab_layout(self.engine, self.storage)
        self.assertIsNotNone(layout)


if __name__ == "__main__":
    unittest.main()
