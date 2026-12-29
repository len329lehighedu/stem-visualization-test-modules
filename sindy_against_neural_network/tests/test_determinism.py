"""AC2: identical settings and seed give bit-identical coefficients."""
import unittest

import numpy as np

from engine import systems
from engine.model import Engine


def _fit(noise, seed):
    t, clean, observed = systems.generate_trajectory("van_der_pol", noise, seed)
    data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
    cfg = dict(system="van_der_pol", noise_sd=noise, seed=seed, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central")
    return Engine().fit(data, cfg)


class TestAC2Determinism(unittest.TestCase):
    def test_ac2_same_settings_identical_coefficients(self):
        a = _fit(0.0, 0)
        b = _fit(0.0, 0)
        self.assertTrue(np.array_equal(a["coefficients"], b["coefficients"]))

    def test_ac2_noisy_fit_identical(self):
        a = _fit(0.05, 7)
        b = _fit(0.05, 7)
        self.assertTrue(np.array_equal(a["coefficients"], b["coefficients"]))


if __name__ == "__main__":
    unittest.main()
