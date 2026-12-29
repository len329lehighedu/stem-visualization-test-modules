"""Town graph tests (AC1, AC7)."""
import unittest

import numpy as np

from engine.town import build_town
from engine.settings import N_PEOPLE, OutbreakSettings
from engine.simulate import run_outbreak


class TestTown(unittest.TestCase):
    def test_tc_eng_03_same_seed_identical_different_seed_differs(self):
        """T-ENG-03 AC7: same settings and seed identical; different seed changes trajectory."""
        s = OutbreakSettings(seed=1)
        a = run_outbreak(s, seed=1)
        b = run_outbreak(s, seed=1)
        self.assertTrue(np.array_equal(a.states, b.states))
        self.assertTrue(np.array_equal(a.infector, b.infector))
        c = run_outbreak(s, seed=2)
        self.assertFalse(np.array_equal(a.states, c.states))

    def test_town_has_400_people_and_edges(self):
        """AC1: town has the fixed population and contact edges."""
        t = build_town(7, "spatial")
        self.assertEqual(t.positions.shape, (N_PEOPLE, 2))
        self.assertGreater(len(t.edges), 0)
        self.assertEqual(t.edges.shape[1], 2)

    def test_town_reproducible(self):
        """AC7: town graph seed 7 is reproducible."""
        a = build_town(7, "spatial")
        b = build_town(7, "spatial")
        self.assertTrue(np.array_equal(a.edges, b.edges))

    def test_tc_eng_14_calibration_spatial(self):
        """T-ENG-14 AC3: first-generation secondaries within 25% of target R0 (seeds 0-99)."""
        s = OutbreakSettings(r0=3.0)
        vals = []
        for seed in range(100):
            res = run_outbreak(s, seed=seed)
            first = np.flatnonzero(res.infector >= 0)
            infectors = res.infector[first]
            cases = np.flatnonzero(res.infect_day == 0)
            vals.append(np.isin(infectors, cases).sum() / max(len(cases), 1))
        mean_first = float(np.mean(vals))
        self.assertLess(abs(mean_first - 3.0) / 3.0, 0.25)

    def test_tc_ui_09_seed_reruns_identical(self):
        """T-UI-09 AC7: same seed twice gives identical map data."""
        s = OutbreakSettings(seed=5)
        a = run_outbreak(s)
        b = run_outbreak(s)
        self.assertTrue(np.array_equal(a.states[-1], b.states[-1]))
