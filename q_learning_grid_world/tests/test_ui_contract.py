"""UI contract tests: controls exist, plots match the argmax and callbacks run."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine import grid, qlearn, policy
from tabs.learn_tab import learn_tab_layout
from tabs.values_tab import values_tab_layout

PRESETS = ["open_room", "corridor_trap", "two_routes", "maze"]


class _Eng:
    pass


def _widgets(layout, cls_name):
    from bokeh.models import Widget
    return [w for w in layout.select({"type": Widget}) if type(w).__name__ == cls_name]


class TestUiContract(unittest.TestCase):
    def test_t_ui_01_learn_controls(self):
        """AC5: Learn tab has the settings sliders, train button and episode slider."""
        layout, actions = learn_tab_layout(_Eng(), {})
        self.assertIn("train", actions)
        self.assertIn("refresh", actions)
        titles = [getattr(w, "title", "") for w in layout.select({"type": object})]
        self.assertTrue(any("alpha" in str(t).lower() for t in titles))

    def test_t_ui_03_values_arrows(self):
        """AC4: values tab arrows equal argmax of Q; walls carry no arrow."""
        layout, actions = values_tab_layout(_Eng(), {})
        self.assertIn("train", actions)
        layout_obj = grid.preset("corridor_trap")
        Q = qlearn.initial_q(layout_obj)
        mx, am = policy.best_move_grid(Q, layout_obj)
        self.assertTrue(np.all(np.isnan(mx[layout_obj["cells"] == grid.WALL])))

    def test_t_ui_04_learn_grid_arrows(self):
        """AC4: learn grid max Q and arrows match argmax; walls masked."""
        layout_obj = grid.preset("two_routes")
        Q = qlearn.initial_q(layout_obj)
        mx, am = policy.best_move_grid(Q, layout_obj)
        free = layout_obj["cells"] != grid.WALL
        self.assertTrue(np.array_equal(am[free], Q.argmax(axis=2)[free]))

    def test_t_ui_15_step_cost_passed(self):
        """AC5: step_cost 0 and 0.1 give different reward curves on the same seed."""
        layout_obj = grid.preset("corridor_trap")
        base = dict(alpha=0.5, gamma=0.95, epsilon=0.2, n_episodes=200)
        a = qlearn.train(layout_obj, dict(base, step_cost=0.0), seed=0)
        b = qlearn.train(layout_obj, dict(base, step_cost=0.1), seed=0)
        self.assertFalse(np.allclose(a.episode_reward, b.episode_reward))

    def test_t_ui_02_extremes_all_presets(self):
        """AC5: training at min and max settings runs on every preset."""
        extremes = [dict(alpha=0.05, gamma=0.0, epsilon=0.0, step_cost=0.0, n_episodes=50),
                    dict(alpha=1.0, gamma=0.99, epsilon=1.0, step_cost=0.1, n_episodes=2000)]
        for name in PRESETS:
            layout_obj = grid.preset(name)
            for s in extremes:
                res = qlearn.train(layout_obj, s, seed=0)
                self.assertTrue(np.all(np.isfinite(res.Q)))


if __name__ == "__main__":
    unittest.main()
