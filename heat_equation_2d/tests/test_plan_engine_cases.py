"""Engine tests for plan cases T-E13 and T-E14 (single step and paired plates)."""

import os
import sys
import unittest

import numpy as np

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MODULE_DIR)

from engine.heat_solver import dt_max  # noqa: E402
from engine.model import Engine  # noqa: E402


class TestPlanEngineCases(unittest.TestCase):
    def test_t_e13_single_step_advances_both_plates(self):
        """AC4: T-E13 single_step advances exactly one step on both plates; field changes; counter +1."""
        e = Engine()
        e.setup(spots=[(0.5, 0.5)])
        stable_before = e.stable.field.copy()
        unstable_before = e.unstable.field.copy()
        n_stable = e.stable.step_count
        n_unstable = e.unstable.step_count

        returned = e.single_step()

        self.assertEqual(e.stable.step_count, n_stable + 1)
        self.assertEqual(e.unstable.step_count, n_unstable + 1)
        self.assertFalse(np.array_equal(stable_before, e.stable.field))
        self.assertFalse(np.array_equal(unstable_before, e.unstable.field))
        self.assertIs(returned, e.unstable.field)

    def test_t_e14_paired_plates_share_start_and_keep_separate_states(self):
        """AC2,AC6: T-E14 two plates from one setup start identical; stable at 0.8*dt_max, unstable at 1.2*dt_max."""
        e = Engine()
        limit = dt_max(e.N, e.alpha)
        e.setup(dt=1.2 * limit, spots=[(0.5, 0.5)])

        self.assertTrue(np.array_equal(e.stable.field, e.unstable.field))
        self.assertAlmostEqual(e.stable.dt, 0.8 * limit, delta=1e-12 * limit)
        self.assertAlmostEqual(e.unstable.dt, 1.2 * limit, delta=1e-12 * limit)
        self.assertIsNot(e.stable, e.unstable)
        self.assertIsNot(e.stable.field, e.unstable.field)

        e.run_steps(20)

        self.assertIsNot(e.stable.field, e.unstable.field)
        self.assertFalse(np.array_equal(e.stable.field, e.unstable.field))
        self.assertEqual(e.stable.step_count, e.unstable.step_count)


if __name__ == "__main__":
    unittest.main()
