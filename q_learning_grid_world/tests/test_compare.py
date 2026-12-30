"""Tests for the exploration comparison and stage mapping."""
import unittest

from engine import grid, experiment, oracle

SETTINGS = dict(alpha=0.5, gamma=0.95, epsilon=0.0, step_cost=0.04, n_episodes=500)


class TestCompare(unittest.TestCase):
    def test_t_cmp_01_route_differs(self):
        """AC8: epsilon 0 route differs from epsilon 0.3 in at least 14 of 20 seeds."""
        layout = grid.preset("corridor_trap")
        best = oracle.bfs_length(layout, layout["start"])
        differ = 0
        for seed in range(20):
            res = experiment.compare(layout, SETTINGS, 0.3, seed, "final")
            a = res["route_a"]
            b = res["route_b"]
            if (a["outcome"] != "goal" or len(a["actions"]) != len(b["actions"])):
                differ += 1
        self.assertGreaterEqual(differ, 14)

    def test_t_cmp_02_explorer_optimal(self):
        """AC8: epsilon 0.3 greedy path equals BFS length in at least 18 of 20 seeds."""
        layout = grid.preset("corridor_trap")
        best = oracle.bfs_length(layout, layout["start"])
        ok = 0
        for seed in range(20):
            res = experiment.compare(layout, SETTINGS, 0.3, seed, "final")
            b = res["route_b"]
            if b["outcome"] == "goal" and len(b["actions"]) == best:
                ok += 1
        self.assertGreaterEqual(ok, 18)

    def test_t_cmp_03_same_seed_and_stages(self):
        """AC8: compare returns both runs; stage_episode maps early, mid, final to logged episodes."""
        layout = grid.preset("corridor_trap")
        res = experiment.compare(layout, SETTINGS, 0.3, 0, "early")
        self.assertIn("route_a", res)
        self.assertIn("route_b", res)
        self.assertIn("steps_a", res)
        self.assertIn("steps_b", res)
        for stage in ("early", "mid", "final"):
            ep = experiment.stage_episode(stage, 500)
            self.assertEqual(ep % 10, 0)
            self.assertGreater(ep, 0)


if __name__ == "__main__":
    unittest.main()
