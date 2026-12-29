"""Scientific oracle: final size, herd threshold, tree invariants, sanity checks."""
import unittest

import numpy as np

from engine.analytic import final_size
from engine.simulate import run_outbreak
from engine.tree import offspring_counts

N = 2000


def _run(r0, vacc, seed, isolation=0.0, delay=0.0, beds=60, n=N):
    return run_outbreak({
        "r0": r0, "infectious_days": 5, "vaccination_pct": vacc,
        "isolation_pct": isolation, "isolation_delay_days": delay,
        "beds": beds, "town_type": "simple", "seed": seed,
    }, n=n, days=120)


def _attack(tl):
    p = tl["person"]["state"]
    return float(np.sum(p != "S") - np.sum(p == "V")) / tl["n"]


def _take_off_mean(r0, vacc, seeds):
    vals = [_attack(_run(r0, vacc, s)) for s in seeds]
    return np.mean([v for v in vals if v > 0.10]), vals


class TestOracle(unittest.TestCase):
    def test_tc_sci_01_final_size(self):
        """AC1: take-off attack within 0.03 of the analytic final size, R0 1.5, 2, 3."""
        for r0 in (1.5, 2.0, 3.0):
            with self.subTest(r0=r0):
                mean_att, _ = _take_off_mean(r0, 0, range(1, 31))
                self.assertAlmostEqual(mean_att, final_size(r0), delta=0.03)

    def test_tc_sci_02_final_size_vaccinated(self):
        """AC1: R0=3 with 30% vaccination within 0.03 of z = 0.7(1 - exp(-3z))."""
        mean_att, _ = _take_off_mean(3.0, 30, range(1, 31))
        self.assertAlmostEqual(mean_att, final_size(3.0, 0.7), delta=0.03)

    def test_tc_sci_03_herd_r0_2(self):
        """AC2: R0=2, coverage 0.60 at most 10% major; 0.35 at least 50% take-off over 20 seeds."""
        above = [_attack(_run(2.0, 60, s, n=2000)) > 0.05 for s in range(1, 21)]
        below = [_attack(_run(2.0, 35, s, n=2000)) > 0.05 for s in range(1, 21)]
        self.assertLessEqual(np.mean(above), 0.10)
        self.assertGreaterEqual(np.mean(below), 0.50)

    def test_tc_sci_04_herd_r0_3(self):
        """AC2: R0=3, coverage 0.77 at most 10% major; 0.52 at least 90% major."""
        above = [_attack(_run(3.0, 77, s)) > 0.05 for s in range(1, 6)]
        below = [_attack(_run(3.0, 52, s)) > 0.05 for s in range(1, 6)]
        self.assertLessEqual(np.mean(above), 0.10)
        self.assertGreaterEqual(np.mean(below), 0.90)

    def test_tc_sci_05_tree_invariants(self):
        """AC1,AC9: one earlier infector each; node count; offspring sum; mean offspring near R0."""
        tl = _run(2.5, 0, 3)
        p = tl["person"]
        infected = ~np.isnan(p["infection_day"])
        non_seed = infected & ~p["is_seed"]
        for i in np.nonzero(non_seed)[0]:
            self.assertGreaterEqual(p["infector_id"][i], 0)
            self.assertLess(p["infection_day"][p["infector_id"][i]], p["infection_day"][i])
        s0 = tl["initial_susceptible"]
        s_end = tl["counts"]["S"][-1]
        self.assertEqual(int(infected.sum()), s0 - s_end + 5)
        off = offspring_counts(p)
        self.assertEqual(int(off.sum()), int(infected.sum()) - 5)
        first = np.argsort(np.where(infected, p["infection_day"], np.inf))[:100]
        first = first[infected[first]]
        if len(first) >= 20:
            self.assertLess(abs(off[first].mean() - 2.5) / 2.5, 0.20 + 0.25)

    def test_tc_sci_06_sanity(self):
        """AC4,AC2: R0 0.8 small; full vaccination no infection; determinism; isolation lowers peak."""
        small = [_attack(_run(0.8, 0, s, n=N)) < 0.05 for s in range(1, 31)]
        self.assertGreaterEqual(np.mean(small), 0.90)
        full = _run(2.5, 100, 1)
        self.assertEqual(int(full["counts"]["I"].max()), 0)
        a = _run(2.5, 0, 4)
        b = _run(2.5, 0, 4)
        self.assertTrue(np.array_equal(a["counts"]["I"], b["counts"]["I"]))
        peak_none = np.mean([_run(2.5, 0, s, isolation=0).get("counts")["I"].max() for s in range(1, 31)])
        peak_iso = np.mean([_run(2.5, 0, s, isolation=80, delay=0).get("counts")["I"].max() for s in range(1, 31)])
        self.assertLessEqual(peak_iso, peak_none)

    def test_tc_sci_07_degenerate(self):
        """AC4: R0 0.8, full vaccination? combined measures run and peak is below no-measures peak."""
        none = _run(2.5, 0, 2)
        deg = run_outbreak({
            "r0": 0.8, "infectious_days": 5, "vaccination_pct": 100,
            "isolation_pct": 100, "isolation_delay_days": 0,
            "beds": 0, "town_type": "simple", "seed": 2,
        }, n=N, days=120)
        self.assertLess(deg["counts"]["I"].max(), none["counts"]["I"].max())


if __name__ == "__main__":
    unittest.main()
