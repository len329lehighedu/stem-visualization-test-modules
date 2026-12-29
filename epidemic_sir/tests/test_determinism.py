"""Determinism (AC3, AC8): the same seed reproduces identical output; a different seed differs."""
import unittest

import numpy as np

from engine.simulate import run_outbreak


def _params(seed):
    return dict(r0=2.5, infectious_days=5, vaccination_pct=20, isolation_pct=30,
                isolation_delay_days=2, beds=60, town_type="simple", seed=seed)


class TestDeterminism(unittest.TestCase):
    def test_tc_det_01_same_seed_identical(self):
        """Same seed and parameters give identical counts and person table."""
        a = run_outbreak(_params(7))
        b = run_outbreak(_params(7))
        for key in ("S", "I", "R", "V", "D", "severe", "beds_used"):
            self.assertTrue(np.array_equal(a["counts"][key], b["counts"][key]))
        self.assertTrue(np.array_equal(a["person"]["infector_id"], b["person"]["infector_id"]))
        self.assertTrue(np.array_equal(a["person"]["state"], b["person"]["state"]))

    def test_tc_det_01_different_seed_differs(self):
        """A different seed changes the infected curve."""
        a = run_outbreak(_params(7))
        c = run_outbreak(_params(8))
        self.assertFalse(np.array_equal(a["counts"]["I"], c["counts"]["I"]))


if __name__ == "__main__":
    unittest.main()
