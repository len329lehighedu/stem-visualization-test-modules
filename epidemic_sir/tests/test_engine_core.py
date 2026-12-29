"""Engine invariants: state counts, person table, tree, pairing, prediction, determinism."""
import unittest

import numpy as np

from engine.simulate import run_outbreak
from engine.town import build_town
from engine.sweep import coverage_sweep
from engine.tree import tree_layout
from engine.compare import pair_curves
from engine.predict import record_prediction, reveal


def _params(**kw):
    base = dict(r0=2.5, infectious_days=5, vaccination_pct=0, isolation_pct=0,
                isolation_delay_days=2, beds=60, town_type="simple", seed=1)
    base.update(kw)
    return base


class TestEngineCore(unittest.TestCase):
    def test_tc_eng_03_bad_population_raises(self):
        """AC4: non-positive or non-integer population raises ValueError."""
        for bad in (0, -5, 2.5, True):
            with self.subTest(n=bad):
                with self.assertRaises(ValueError):
                    build_town(bad, "simple", 1)

    def test_tc_eng_04_counts_sum_to_n(self):
        """AC3,AC8: S+I+R+V+D equals N at every step; snapshots and days align."""
        tl = run_outbreak(_params(vaccination_pct=20))
        c = tl["counts"]
        total = c["S"] + c["I"] + c["R"] + c["V"] + c["D"]
        self.assertTrue(np.all(total == tl["n"]))
        self.assertEqual(len(tl["times"]), len(c["S"]))
        self.assertEqual(len(tl["snapshots"]), len(tl["snap_steps"]))

    def test_tc_eng_05_person_table(self):
        """AC3: states valid; seeds and never-infected have empty infector."""
        tl = run_outbreak(_params())
        p = tl["person"]
        self.assertTrue(set(np.unique(p["state"])) <= {"S", "I", "R", "V", "D"})
        self.assertTrue(np.all(p["infector_id"][p["is_seed"]] < 0))
        infected = ~np.isnan(p["infection_day"])
        non_seed = infected & ~p["is_seed"]
        self.assertTrue(np.all(p["infector_id"][non_seed] >= 0))
        self.assertTrue(np.all(p["infector_id"][~infected] < 0))

    def test_tc_eng_06_sweep_shape(self):
        """AC2: 11 coverage points, 8 runs each, threshold 1 - 1/R0."""
        res = coverage_sweep(2.0, n=300, runs=2)
        self.assertEqual(len(res["coverage"]), 11)
        self.assertAlmostEqual(res["threshold_pct"], 50.0)
        self.assertTrue(all(0.0 <= r <= 1.0 for r in res["takeoff_share"]))

    def test_tc_eng_07_tree_edges_forward(self):
        """AC9: one node per infected; edges go from earlier to later infections."""
        tl = run_outbreak(_params())
        lay = tree_layout(tl["person"])
        infected = int(np.sum(~np.isnan(tl["person"]["infection_day"])))
        self.assertEqual(len(lay["nodes"]["id"]), infected)
        day = tl["person"]["infection_day"]
        for a, b in lay["edges"]:
            self.assertLessEqual(day[a], day[b])

    def test_tc_eng_08_pair_curves_aligned(self):
        """AC8: pinned and new timelines of different lengths pair without error."""
        a = run_outbreak(_params(), days=60)
        b = run_outbreak(_params(), days=90)
        out = pair_curves(a, b)
        self.assertEqual(len(out["day"]), len(out["pinned_infected"]))
        self.assertEqual(len(out["day"]), len(out["new_infected"]))

    def test_tc_eng_09_prediction_order(self):
        """AC7: prediction is stored before reveal; reveal reports correctness."""
        pred = record_prediction("stops the outbreak")
        with self.assertRaises(ValueError):
            reveal(None, run_outbreak(_params()))
        tl = run_outbreak(_params(vaccination_pct=100))
        rev = reveal(pred, tl)
        self.assertIn("correct", rev)
        self.assertTrue(rev["correct"])

    def test_tc_eng_12_structured_town(self):
        """AC3: structured town has households of size 1-6 and runs for seeds 1 and 2."""
        for seed in (1, 2):
            town = build_town(300, "structured", seed)
            _, counts = np.unique(town["household"], return_counts=True)
            self.assertTrue(np.all((counts >= 1) & (counts <= 6)))
            run_outbreak(_params(town_type="structured", seed=seed))

    def test_tc_det_01_determinism(self):
        """AC3,AC8: same seed identical; different seed differs."""
        a = run_outbreak(_params(seed=7))
        b = run_outbreak(_params(seed=7))
        c = run_outbreak(_params(seed=8))
        self.assertTrue(np.array_equal(a["counts"]["I"], b["counts"]["I"]))
        self.assertFalse(np.array_equal(a["counts"]["I"], c["counts"]["I"]))


if __name__ == "__main__":
    unittest.main()
