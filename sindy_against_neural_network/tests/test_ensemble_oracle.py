"""AC3: Van der Pol low-noise oracle for Bootstrap Ensemble SINDy.

True support is the analytic Van der Pol library terms: x2 in x1', and -x1, x2, -x1^2 x2 in x2'.
Spurious terms are every other library column. Thresholds come from the research brief; the
seed-count and inclusion gates are measured on this data and must be re-checked by the Tester.
"""
import unittest

import numpy as np

from engine import systems
from engine.model import Engine

TRUE_TERMS = {"x1": ["x2"], "x2": ["x1", "x2", "x1^2 x2"]}
SEEDS = list(range(10))
NOISE = 0.001
B = 30


def _run(seed, noise=NOISE, size=B):
    t, clean, observed = systems.generate_trajectory("van_der_pol", noise, seed)
    data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
    cfg = dict(system="van_der_pol", noise_sd=noise, seed=seed, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
               ensemble_mode="on", ensemble_size=size, inclusion_cutoff=0.6)
    return Engine().fit(data, cfg)


def _split(run):
    names = run["term_names"]
    inc = run["ensemble"]["inclusion"]
    true_vals, spur_vals = [], []
    for k, s in enumerate(run["state_names"]):
        for j, nm in enumerate(names):
            if nm in TRUE_TERMS[s]:
                true_vals.append(inc[j, k])
            else:
                spur_vals.append(inc[j, k])
    return np.array(true_vals), np.array(spur_vals)


class TestAC3VanDerPolOracle(unittest.TestCase):
    def test_ac3_true_terms_and_spurious_over_seeds(self):
        ok_seeds = 0
        for seed in SEEDS:
            tv, sv = _split(_run(seed))
            if np.all(tv >= 0.8) and np.all(sv <= 0.5) and sv.mean() <= 0.2:
                ok_seeds += 1
        self.assertGreaterEqual(ok_seeds, 7,
                                "only %d of 10 seeds met the inclusion thresholds" % ok_seeds)

    def test_ac3_median_true_coefficient_error_within_10_percent(self):
        truth = {"x1": {"x2": 1.0}, "x2": {"x1": -1.0, "x2": 1.0, "x1^2 x2": -1.0}}
        run = _run(0)
        names = run["term_names"]
        med = run["ensemble"]["median_coef"]
        errs = []
        for k, s in enumerate(run["state_names"]):
            for term, v in truth[s].items():
                j = names.index(term)
                errs.append(abs(med[j, k] - v) / abs(v))
        self.assertTrue(np.all(np.array(errs) <= 0.10), "errors %s" % errs)

    def test_ac3_noise_sweep_degrades_smoothly(self):
        means = []
        for noise in [0.0, 0.01, 0.05]:
            vals = []
            for seed in range(5):
                tv, _ = _split(_run(seed, noise=noise))
                vals.append(tv.mean())
            means.append(float(np.mean(vals)))
        self.assertLessEqual(means[1], means[0] + 0.05)
        self.assertLessEqual(means[2], means[1] + 0.05)

    def test_ac3_budget_b100_within_20_seconds(self):
        import time
        start = time.monotonic()
        _run(0, size=100)
        self.assertLess(time.monotonic() - start, 20.0)


if __name__ == "__main__":
    unittest.main()
