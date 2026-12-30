"""Tests for the greedy walk logic."""
import unittest

from engine import grid, qlearn, policy

DEFAULTS = dict(alpha=0.5, gamma=0.95, epsilon=0.2, step_cost=0.04, n_episodes=300)


class TestWalk(unittest.TestCase):
    def test_t_pol_03_wall_and_goal_start_message(self):
        """AC6: a wall or goal start raises a ValueError with a readable message."""
        layout = grid.preset("maze")
        Q = qlearn.initial_q(layout)
        wr, wc = [int(v) for v in __import__("numpy").argwhere(layout["cells"] == grid.WALL)[0]]
        gr, gc = layout["goal"]
        for cell in [(wr, wc), (gr, gc)]:
            with self.assertRaises(ValueError) as cm:
                policy.greedy_path(Q, layout, cell)
            self.assertTrue(str(cm.exception))

    def test_t_walk_stops_at_goal_or_trap(self):
        """AC6: a trained greedy walk stops at goal, trap or the 50-move limit."""
        layout = grid.preset("corridor_trap")
        res = qlearn.train(layout, DEFAULTS, seed=0)
        path = policy.greedy_path(res.Q, layout, layout["start"], max_steps=50)
        self.assertIn(path["outcome"], ("goal", "trap", "limit"))
        self.assertLessEqual(len(path["actions"]), 50)


if __name__ == "__main__":
    unittest.main()
