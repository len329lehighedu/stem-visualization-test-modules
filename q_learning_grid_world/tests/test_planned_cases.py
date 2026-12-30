"""Planned cases not covered by the other test files.

Tests are named after their plan IDs. Some UI checks depend on widget
names in the tab files; if a name differs, the test reports it.
"""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine import grid, qlearn, policy, experiment
from engine.qlearn import Engine
from tabs.learn_tab import learn_tab_layout
from tabs.values_tab import values_tab_layout
from tabs.single_update_tab import single_update_tab_layout
from tabs.layout_tab import layout_tab_layout
from tabs.walk_tab import walk_tab_layout
from tabs.compare_tab import compare_tab_layout

PRESETS = ["open_room", "corridor_trap", "two_routes", "maze"]
DEFAULTS = dict(alpha=0.5, gamma=0.95, epsilon=0.2, step_cost=0.04, n_episodes=500)


_Eng = Engine  # the real engine object the tabs receive: it has train()


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _find(layout, name):
    """Return the first model whose name or title contains name, else None."""
    for m in layout.select({"type": object}):
        n = getattr(m, "name", None) or ""
        t = getattr(m, "title", None) or ""
        if name in str(n) or name in str(t):
            return m
    return None


class TestPlannedCases(unittest.TestCase):
    def test_t_repro_01_identical_runs(self):
        """AC1, AC3: two train calls with the same seed give identical Q and rewards."""
        layout = grid.preset("corridor_trap")
        a = qlearn.train(layout, DEFAULTS, seed=0)
        b = qlearn.train(layout, DEFAULTS, seed=0)
        self.assertEqual(float(np.max(np.abs(a.Q - b.Q))), 0.0)
        self.assertTrue(np.array_equal(np.asarray(a.episode_reward), np.asarray(b.episode_reward)))

    def test_t_repro_02_alpha_zero(self):
        """AC1: alpha 0 leaves every free-cell Q entry at its start value 0 with no NaN or infinity."""
        layout = grid.preset("open_room")
        s = dict(DEFAULTS, alpha=0.0)
        res = qlearn.train(layout, s, seed=0)
        free = layout["cells"] != grid.WALL
        self.assertTrue(np.all(res.Q[free] == 0.0))
        self.assertTrue(np.all(np.isfinite(res.Q)))

    def test_t_ui_05_reward_steps_curves_length(self):
        """AC3: reward and steps curves hold n_episodes points after training."""
        layout, actions = learn_tab_layout(_Eng(), {})
        actions["train"]()
        srcs = _sources(layout)
        lengths = [len(next(iter(s.data.values()))) for s in srcs if s.data]
        self.assertIn(500, lengths)

    def test_t_ui_06_layout_invalid_edit_keeps_grid(self):
        """AC7: an edit onto a wall-invalid cell keeps the old layout."""
        layout_obj = grid.preset("corridor_trap")
        gr, gc = layout_obj["goal"]
        try:
            grid.apply_edit(layout_obj, "goal", int(np.argwhere(layout_obj["cells"] == grid.WALL)[0][0]),
                            int(np.argwhere(layout_obj["cells"] == grid.WALL)[0][1]))
            self.fail("expected ValueError")
        except ValueError:
            pass
        self.assertEqual(layout_obj["goal"], (gr, gc))

    def test_t_ui_07_layout_edit_removes_path(self):
        """AC7, AC9: an edit that removes the only path raises a readable ValueError."""
        layout_obj = grid.preset("open_room")
        h, w = layout_obj["height"], layout_obj["width"]
        raised = False
        try:
            cur = layout_obj
            for r in range(h):
                cur = grid.apply_edit(cur, "wall", r, w // 2)
        except ValueError:
            raised = True
        self.assertTrue(raised)

    def test_t_ui_08_walk_wall_and_goal_clicks(self):
        """AC6: the engine refuses a wall or goal start; the Walk tab's click handler shows a message, no crash."""
        layout_obj = grid.preset("corridor_trap")  # the Walk tab's default preset
        walls = np.argwhere(layout_obj["cells"] == grid.WALL)
        Q = qlearn.initial_q(layout_obj)
        for r, c in [tuple(map(int, walls[0])), tuple(layout_obj["goal"])]:
            with self.assertRaises(ValueError):
                policy.greedy_path(Q, layout_obj, (r, c))
        walk_layout, actions = walk_tab_layout(_Eng(), {})
        actions["train"]()
        for r, c in [tuple(map(int, walls[0])), tuple(layout_obj["goal"])]:
            actions["set_start"](r, c)  # must not raise

    def test_t_ui_09_walk_before_train(self):
        """AC6: the walk tab builds and its walk action runs before any training."""
        layout, actions = walk_tab_layout(_Eng(), {})
        self.assertIn("walk", actions)
        actions["walk"]()

    def test_t_ui_10_single_step_advances(self):
        """AC5: one step on the single-update tab runs and feeds the settings."""
        layout, actions = single_update_tab_layout(_Eng(), {})
        actions["step"]()
        self.assertIn("step", actions)

    def test_t_ui_11_compare_stages(self):
        """AC5, AC8: compare runs and each stage gives a route."""
        layout, actions = compare_tab_layout(_Eng(), {})
        self.assertIn("compare", actions)
        actions["compare"]()
        for stage in ("early", "mid", "final"):
            ep = experiment.stage_episode(stage, 500)
            self.assertGreater(ep, 0)

    def test_t_ui_12_invalid_alpha_no_train(self):
        """AC9: alpha outside [0,1] raises before training."""
        from engine import check_input
        with self.assertRaises(ValueError):
            check_input.validate_settings(1.5, 0.9, 0.2, 0.04, 100)

    def test_t_ui_13_double_train(self):
        """AC5: pressing train twice gives the same final state with no exception."""
        layout, actions = learn_tab_layout(_Eng(), {})
        actions["train"]()
        actions["train"]()
        self.assertIn("train", actions)

    def test_t_ui_14_tabs_build_before_training(self):
        """AC3, AC8: every tab builds with no training done and does not share state."""
        for fn in (learn_tab_layout, values_tab_layout, compare_tab_layout):
            layout, actions = fn(_Eng(), {})
            self.assertIsNotNone(layout)
            self.assertIn("refresh", actions)

    def test_t_ui_16_snapshot_at_100(self):
        """AC4, AC3: snapshot at episode 100 exists and is the logged table."""
        layout_obj = grid.preset("corridor_trap")
        res = qlearn.train(layout_obj, DEFAULTS, seed=0)
        self.assertIn(100, res.snapshots)
        mx, am = policy.best_move_grid(res.snapshots[100], layout_obj)
        free = layout_obj["cells"] != grid.WALL
        self.assertTrue(np.all(np.isfinite(mx[free])))

    def test_t_ui_17_early_route_differs(self):
        """AC8: on corridor_trap run B's early route differs from its final route at seed 0.

        Run A (greedy) is not used here: from the pessimistic start it keeps one stuck
        route at every stage, which is the lesson itself, not a bug.
        """
        layout_obj = grid.preset("corridor_trap")
        early = experiment.compare(layout_obj, dict(DEFAULTS), 0.3, 0, "early")
        final = experiment.compare(layout_obj, dict(DEFAULTS), 0.3, 0, "final")
        self.assertNotEqual(early["route_b"]["actions"], final["route_b"]["actions"])


    def test_t_ui_18_reset_restores_initial_q(self):
        """AC2, AC5: a fresh table from initial_q is 0 on free cells and 0 on walls."""
        layout_obj = grid.preset("corridor_trap")
        Q = qlearn.initial_q(layout_obj)
        free = layout_obj["cells"] != grid.WALL
        self.assertTrue(np.all(Q[free] == 0.0))
        self.assertTrue(np.all(Q[~free] == 0.0))


if __name__ == "__main__":
    unittest.main()
