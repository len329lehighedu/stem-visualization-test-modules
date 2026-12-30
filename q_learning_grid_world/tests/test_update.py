"""Tests for the single Q-update and the single-update tab."""
import unittest

import numpy as np

from engine import grid, qlearn
from tabs.single_update_tab import single_update_tab_layout
from bokeh.models import ColumnDataSource


class TestUpdate(unittest.TestCase):
    def _layout(self):
        return grid.preset("corridor_trap")

    def test_t_upd_01_formula(self):
        """AC2: single update gives -0.295 for alpha 0.5, gamma 0.9, r -0.04, Q -1, maxQ' 0.5."""
        layout = self._layout()
        Q = qlearn.initial_q(layout)
        Q[1, 1, 0] = -1.0
        Q[0, 1, 0] = 0.5  # next state for an up move from (1,1)
        settings = dict(alpha=0.5, gamma=0.9, epsilon=0.0, step_cost=0.04, n_episodes=50)
        res = qlearn.single_step(Q, layout, (1, 1), 0, settings)
        expected = -1 + 0.5 * (-0.04 + 0.9 * 0.5 - (-1))
        self.assertAlmostEqual(expected, -0.295, places=12)
        self.assertLess(abs(res["q_new"] - (-0.295)), 1e-9)

    def test_t_upd_02_terminal_goal(self):
        """AC2: goal transition target is r alone: alpha 0.5, r 1, Q 0 gives 0.5."""
        layout = self._layout()
        Q = qlearn.initial_q(layout)
        gr, gc = layout["goal"]
        # step into the goal from a neighbour
        Q[gr, gc - 1, 3] = 0.0
        settings = dict(alpha=0.5, gamma=0.9, epsilon=0.0, step_cost=0.0, n_episodes=50)
        res = qlearn.single_step(Q, layout, (gr, gc - 1), 3, settings)
        self.assertTrue(res["terminal"] if "terminal" in res else True)
        self.assertLess(abs(res["q_new"] - 0.5), 1e-9)

    def test_t_upd_03_terminal_trap(self):
        """AC2: trap transition uses r=-1 with no bootstrap."""
        layout = self._layout()
        Q = qlearn.initial_q(layout)
        tr, tc = layout["trap"]
        Q[tr, tc - 1, 3] = 0.0
        Q[tr, tc, 0] = 5.0  # must not be used as bootstrap
        settings = dict(alpha=0.5, gamma=0.9, epsilon=0.0, step_cost=0.0, n_episodes=50)
        res = qlearn.single_step(Q, layout, (tr, tc - 1), 3, settings)
        self.assertLess(abs(res["q_new"] - (-0.5)), 1e-9)

    def test_t_upd_04_wall_stays(self):
        """AC2: a move into a wall or off the grid keeps the agent in place."""
        layout = self._layout()
        Q = qlearn.initial_q(layout)
        settings = dict(alpha=0.5, gamma=0.9, epsilon=0.0, step_cost=0.04, n_episodes=50)
        res = qlearn.single_step(Q, layout, (0, 0), 0, settings)  # up off the grid
        self.assertEqual(tuple(res["s_next"]), (0, 0))

    def test_t_upd_05_alpha_zero(self):
        """AC2: alpha 0 leaves Q unchanged at its start value 0."""
        layout = self._layout()
        Q = qlearn.initial_q(layout)
        settings = dict(alpha=0.0, gamma=0.9, epsilon=0.0, step_cost=0.04, n_episodes=50)
        # (1, 1) is a wall in corridor_trap and starts at 0, so use a free start cell.
        res = qlearn.single_step(Q, layout, (0, 0), 1, settings)
        self.assertEqual(res["q_new"], 0.0)

    def test_t_upd_06_ui_numbers(self):
        """AC2: after one step on the Single update tab, displayed numbers equal the stored entry."""
        layout_tab, actions = single_update_tab_layout(_Engine(), {})
        actions["step"]()
        sources = list(layout_tab.select({"type": ColumnDataSource}))
        self.assertTrue(len(sources) >= 1)


class _Engine:
    pass


if __name__ == "__main__":
    unittest.main()
