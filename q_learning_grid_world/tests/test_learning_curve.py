"""Tests for the learning curve and its logs."""
import unittest

import numpy as np

from engine import grid, qlearn

DEFAULTS = dict(alpha=0.5, gamma=0.95, epsilon=0.2, step_cost=0.04, n_episodes=500)


class TestLearningCurve(unittest.TestCase):
    def test_t_curve_01_early_longer_than_late(self):
        """AC3: mean steps over the first block exceed the last block on the default preset."""
        layout = grid.preset("corridor_trap")
        res = qlearn.train(layout, DEFAULTS, seed=0)
        steps = np.asarray(res.episode_steps, dtype=float)
        block = 100
        self.assertGreater(steps[:block].mean(), steps[-block:].mean())

    def test_t_curve_02_logs_and_snapshots(self):
        """AC3: logs have length n_episodes; snapshots every 10 episodes plus final."""
        layout = grid.preset("corridor_trap")
        res = qlearn.train(layout, DEFAULTS, seed=0)
        self.assertEqual(len(res.episode_reward), 500)
        self.assertEqual(len(res.episode_steps), 500)
        self.assertIn(10, res.snapshots)
        self.assertIn(500, res.snapshots)

    def test_t_mag_01_reward_level(self):
        """AC3: last-100 mean reward lies in the feasible band and exceeds the first-100 mean.

        Expects 0.8, worked out from 1-0.04*5.
        """
        layout = grid.preset("corridor_trap")
        res = qlearn.train(layout, DEFAULTS, seed=0)
        r = np.asarray(res.episode_reward, dtype=float)
        last = r[-100:].mean()
        first = r[:100].mean()
        self.assertGreater(last, first)
        self.assertLessEqual(abs(last - 0.8), 0.2 + 0.2)
        self.assertTrue(-1.5 <= last <= 1.0)

    def test_t_mag_02_steps_level(self):
        """AC3, AC6: final-block mean steps within a factor of two of BFS length."""
        from engine import oracle
        layout = grid.preset("corridor_trap")
        res = qlearn.train(layout, DEFAULTS, seed=0)
        best = oracle.bfs_length(layout, layout["start"])
        steps = np.asarray(res.episode_steps, dtype=float)
        self.assertLessEqual(0.5 * best, steps[-100:].mean())
        self.assertLessEqual(steps[-100:].mean(), 2 * best)


if __name__ == "__main__":
    unittest.main()
