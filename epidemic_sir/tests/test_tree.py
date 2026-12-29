"""Transmission tree invariants (AC1, AC9): one earlier infector per case, counts, offspring."""
import unittest

import numpy as np

from engine.simulate import run_outbreak
from engine.tree import tree_layout, offspring_counts


def _params(**kw):
    base = dict(r0=2.5, infectious_days=5, vaccination_pct=0, isolation_pct=0,
                isolation_delay_days=0, beds=60, town_type="simple", seed=3)
    base.update(kw)
    return base


class TestTree(unittest.TestCase):
    def test_tc_eng_07_tree_layout_nodes_and_edges(self):
        """AC9: tree_layout has one node per infected person and every edge runs forward in time."""
        tl = run_outbreak(_params())
        person = tl["person"]
        lay = tree_layout(person)
        infected = ~np.isnan(person["infection_day"])
        self.assertEqual(len(lay["nodes"]["id"]), int(infected.sum()))
        self.assertTrue(np.all(lay["nodes"]["generation"] >= 0))
        for a, b in lay["edges"]:
            self.assertLessEqual(person["infection_day"][a], person["infection_day"][b])

    def test_tc_sci_05_one_earlier_infector(self):
        """AC9: every non-seed infected has exactly one earlier infector."""
        tl = run_outbreak(_params())
        person = tl["person"]
        infected = ~np.isnan(person["infection_day"])
        non_seed = infected & ~person["is_seed"]
        for i in np.nonzero(non_seed)[0]:
            inf = person["infector_id"][i]
            self.assertGreaterEqual(inf, 0)
            self.assertLess(person["infection_day"][inf], person["infection_day"][i])

    def test_tc_sci_05_node_count_and_offspring_sum(self):
        """AC1,AC9: node count equals S0 - S_end + 5; offspring sum equals infected minus 5."""
        tl = run_outbreak(_params())
        person = tl["person"]
        infected = ~np.isnan(person["infection_day"])
        s0 = tl["initial_susceptible"]
        s_end = tl["counts"]["S"][-1]
        self.assertEqual(int(infected.sum()), s0 - s_end + 5)
        off = offspring_counts(person)
        self.assertEqual(int(off.sum()), int(infected.sum()) - 5)

    def test_tc_sci_05_mean_offspring_near_r0(self):
        """AC9: mean offspring of the first 100 cases is within 20% of R0 (well-mixed, no measures)."""
        vals = []
        for seed in range(1, 6):
            tl = run_outbreak(_params(seed=seed, r0=2.5), n=2000, days=120)
            person = tl["person"]
            infected = ~np.isnan(person["infection_day"])
            off = offspring_counts(person)
            first = np.argsort(np.where(infected, person["infection_day"], np.inf), kind="stable")[:100]
            first = first[infected[first]]
            if len(first) >= 20:
                vals.append(off[first].mean())
        self.assertTrue(vals)
        self.assertLessEqual(abs(np.mean(vals) - 2.5) / 2.5, 0.20)


if __name__ == "__main__":
    unittest.main()
