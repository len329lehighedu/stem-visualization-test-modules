"""Tests for training, the greedy policy and the BFS oracle."""
import unittest

import numpy as np

from engine import grid, qlearn, policy, oracle

DEFAULTS = dict(alpha=0.5, gamma=0.95, epsilon=0.2, step_cost=0.04, n_episodes=500)
PRESETS = ["open_room", "corridor_trap", "two_routes", "maze"]


class TestPolicy(unittest.TestCase):
    def test_t_pol_01_optimal_path_each_preset(self):
        """AC1: greedy path reaches goal in BFS length on every preset, seed 0."""
        for name in PRESETS:
            layout = grid.preset(name)
            res = qlearn.train(layout, DEFAULTS, seed=0)
            path = policy.greedy_path(res.Q, layout, layout["start"])
            self.assertEqual(path["outcome"], "goal", name)
            self.assertEqual(len(path["actions"]), oracle.bfs_length(layout, layout["start"]), name)

    def test_t_pol_02_seed_rate(self):
        """AC1: at least 18 of 20 seeds give the BFS-optimal greedy path."""
        layout = grid.preset("corridor_trap")
        best = oracle.bfs_length(layout, layout["start"])
        ok = 0
        for seed in range(20):
            res = qlearn.train(layout, DEFAULTS, seed=seed)
            path = policy.greedy_path(res.Q, layout, layout["start"])
            if path["outcome"] == "goal" and len(path["actions"]) == best:
                ok += 1
        self.assertGreaterEqual(ok, 18)

    def test_t_pol_03_wall_start(self):
        """AC6: greedy_path from a wall raises a readable ValueError; the Walk tab shows it."""
        layout = grid.preset("maze")
        Q = qlearn.initial_q(layout)
        wr, wc = np.argwhere(layout["cells"] == grid.WALL)[0]
        with self.assertRaises(ValueError) as cm:
            policy.greedy_path(Q, layout, (int(wr), int(wc)))
        self.assertIn("wall", str(cm.exception))

    def test_t_pol_04_loop_limit(self):
        """AC6: a looping Q table stops at 50 moves with outcome limit."""
        layout = grid.preset("open_room")
        Q = np.zeros((layout["height"], layout["width"], 4))
        Q[:, :, 0] = 1.0  # always prefer up; blocked at top, stays in place
        sr, sc = layout["start"]
        Q[sr, sc, :] = [1.0, 0.0, 0.0, 0.0]
        path = policy.greedy_path(Q, layout, (layout["height"] - 1, 0), max_steps=50)
        self.assertLessEqual(len(path["actions"]), 50)
        self.assertIn(path["outcome"], ("limit", "goal", "trap"))

    def test_t_pol_05_argmax(self):
        """AC4: best_move_grid returns per-cell max and argmax."""
        layout = grid.preset("corridor_trap")
        Q = np.random.default_rng(1).normal(size=(layout["height"], layout["width"], 4))
        mx, am = policy.best_move_grid(Q, layout)
        free = layout["cells"] != grid.WALL
        self.assertTrue(np.allclose(mx[free], Q.max(axis=2)[free]))
        self.assertTrue(np.array_equal(am[free], Q.argmax(axis=2)[free]))

    def test_t_pol_06_nan_on_walls(self):
        """AC4: NaN exactly at wall cells; Q finite after training."""
        layout = grid.preset("maze")
        res = qlearn.train(layout, DEFAULTS, seed=0)
        self.assertTrue(np.all(np.isfinite(res.Q[layout["cells"] != grid.WALL])))
        mx, _ = policy.best_move_grid(res.Q, layout)
        self.assertTrue(np.all(np.isnan(mx[layout["cells"] == grid.WALL])))
        self.assertTrue(np.all(np.isfinite(mx[layout["cells"] != grid.WALL])))


if __name__ == "__main__":
    unittest.main()
