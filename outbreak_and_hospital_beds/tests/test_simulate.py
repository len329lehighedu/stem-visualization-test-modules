"""Simulation invariants and isolation oracle (AC2, AC4)."""
import unittest

import numpy as np

from engine.settings import N_PEOPLE, OutbreakSettings
from engine.simulate import run_outbreak, calibrate_p
from engine.metrics import counts_table, observed_secondaries, r_effective, final_size
from engine.town import build_town


class TestSimulate(unittest.TestCase):
    def test_tc_eng_01_counts_sum_to_population(self):
        """T-ENG-01 AC2: S+I+R+V equals 400 every day for several settings."""
        settings = [OutbreakSettings(), OutbreakSettings(vaccination_coverage=0.6),
                    OutbreakSettings(isolation_delay_days=0, isolation_compliance=1.0)]
        for s in settings:
            res = run_outbreak(s, seed=3)
            table = counts_table(res.states)
            self.assertTrue(np.all(table.sum(axis=1) == N_PEOPLE))
            self.assertTrue(np.all(table >= 0))
            self.assertTrue(np.all(table == table.astype(int)))

    def test_tc_eng_02_states_valid_and_no_reversal(self):
        """T-ENG-02 AC2: codes in {0..3}, shape (days+1, 400), no reversal."""
        res = run_outbreak(OutbreakSettings(), seed=4)
        self.assertEqual(res.states.dtype, np.int8)
        self.assertEqual(res.states.shape[1], N_PEOPLE)
        self.assertTrue(set(np.unique(res.states)).issubset({0, 1, 2, 3}))
        for t in range(1, len(res.states)):
            prev, cur = res.states[t - 1], res.states[t]
            self.assertFalse(np.any((prev == 1) & (cur == 0)))
            self.assertFalse(np.any((prev == 2) & (cur != 2)))

    def test_tc_eng_04_isolation_lowers_secondaries(self):
        """T-ENG-04 AC4: delay 0 and compliance 1 gives fewer secondaries than delay equal to infectious period."""
        fast = OutbreakSettings(isolation_delay_days=0, isolation_compliance=1.0, infectious_days=5)
        slow = OutbreakSettings(isolation_delay_days=5, isolation_compliance=1.0, infectious_days=5)
        f = [observed_secondaries(run_outbreak(fast, seed=s))["mean"] for s in range(20)]
        g = [observed_secondaries(run_outbreak(slow, seed=s))["mean"] for s in range(20)]
        self.assertLess(np.nanmean(f), np.nanmean(g))

    def test_tc_eng_05_r_effective_formula(self):
        """T-ENG-05 AC4: r_effective matches the formula on a grid."""
        for cov in (0.0, 0.5):
            for delay in (0, 2, 5, 14):
                s = OutbreakSettings(vaccination_coverage=cov, isolation_delay_days=delay,
                                     isolation_compliance=0.8, r0=3.0, infectious_days=5)
                D = 5
                expected = 3.0 * (1 - cov * 0.9) * (1 - 0.8 * (1 - min(delay, D) / D))
                self.assertAlmostEqual(r_effective(s), expected, places=9)

    def test_tc_eng_12_r0_below_one_small_outbreaks(self):
        """T-ENG-12 AC3: R0 0.5 mean final size under 10% of N across seeds 0-99."""
        s = OutbreakSettings(r0=0.5)
        finals = [final_size(run_outbreak(s, seed=k)) for k in range(100)]
        self.assertLess(np.mean(finals), 0.10 * N_PEOPLE)

    def test_tc_eng_13_initial_cases_non_immune(self):
        """T-ENG-13 AC2,AC3: initial cases never vaccinated-immune; every other infection has an infector."""
        s = OutbreakSettings(vaccination_coverage=0.95, vaccine_efficacy=1.0)
        for seed in range(10):
            res = run_outbreak(s, seed=seed)
            init = np.flatnonzero(res.infect_day == 0)
            self.assertEqual(len(init), 3)
            self.assertFalse(np.any(res.states[0][init] == 3))
            later = np.flatnonzero(res.infect_day > 0)
            self.assertTrue(np.all(res.infector[later] >= 0))

    def test_tc_ui_10_observed_secondaries_present(self):
        """T-ENG-04 partial: secondaries structure reports count and mean."""
        res = run_outbreak(OutbreakSettings(), seed=2)
        o = observed_secondaries(res)
        self.assertIn("mean", o)
        self.assertIn("n_cases", o)

    def test_calibrate_p_is_probability(self):
        """Calibrated transmission probability lies in (0, 1)."""
        p = calibrate_p(3.0, 7.0, 5)
        self.assertTrue(0.0 < p < 1.0)

    def test_tc_sci_04_isolation_formula(self):
        """T-SCI-04 AC4: early-phase secondaries match q*(1-(1-p)^min(d,D)) within 10% (random mixing, no vaccine, 300 seeds)."""
        town = build_town(7, "random_mixing")
        q = town.excess_degree
        D = 5
        p = calibrate_p(3.0, q, D)
        for d in (0, 2, 5):
            s = OutbreakSettings(isolation_delay_days=d, isolation_compliance=1.0, infectious_days=D)
            vals, n = [], 0
            for seed in range(300):
                res = run_outbreak(s, seed=seed, mode="random_mixing")
                o = observed_secondaries(res)
                if o["n_cases"]:
                    vals.append(o["mean"])
                    n += o["n_cases"]
            expected = q * (1 - (1 - p) ** min(d, D))
            self.assertGreaterEqual(n, 500)
            if expected == 0:
                self.assertEqual(float(np.mean(vals)), 0.0)
            else:
                self.assertLess(abs(np.mean(vals) - expected) / expected, 0.10)
