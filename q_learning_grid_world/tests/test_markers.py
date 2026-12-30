"""Goal, trap and wall markers on the Learn, Values and Single update grids."""
import unittest

from bokeh.models import ColumnDataSource

from engine import grid
from engine.qlearn import train


class _Engine:
    def train(self, layout, settings, seed=0):
        return train(layout, settings, seed=seed)


def _sources(layout_obj):
    return list(layout_obj.select({"type": ColumnDataSource}))


def _has_point(layout_obj, x, y):
    for src in _sources(layout_obj):
        data = src.data
        if "x" in data and "y" in data and x in list(data["x"]) and y in list(data["y"]):
            return True
    return False


class TestMarkers(unittest.TestCase):
    """AC4: goal, trap and walls are marked on the grids of the Learn, Values and Single update tabs."""

    def setUp(self):
        self.storage = {}
        self.layout = grid.preset("corridor_trap")
        self.goal = (self.layout.goal[1], self.layout.goal[0])  # (x, y)
        self.trap = (self.layout.trap[1], self.layout.trap[0])

    def test_learn_grid_marks_goal_and_trap(self):
        from tabs.learn_tab import learn_tab_layout
        layout_obj, actions = learn_tab_layout(_Engine(), self.storage)
        actions["train"]()
        self.assertTrue(_has_point(layout_obj, *self.goal))
        self.assertTrue(_has_point(layout_obj, *self.trap))

    def test_values_grid_marks_goal_and_trap(self):
        from tabs.values_tab import values_tab_layout
        layout_obj, actions = values_tab_layout(_Engine(), self.storage)
        actions["train"]()
        self.assertTrue(_has_point(layout_obj, *self.goal))
        self.assertTrue(_has_point(layout_obj, *self.trap))

    def test_single_update_grid_marks_goal_trap_and_walls(self):
        from tabs.single_update_tab import single_update_tab_layout
        layout_obj, actions = single_update_tab_layout(_Engine(), self.storage)
        actions["refresh"]()
        self.assertTrue(_has_point(layout_obj, *self.goal))
        self.assertTrue(_has_point(layout_obj, *self.trap))
        walls = [(c, r) for r in range(self.layout.height) for c in range(self.layout.width)
                 if self.layout.cells[r][c] == grid.WALL]
        self.assertTrue(walls)
        self.assertTrue(all(_has_point(layout_obj, x, y) for x, y in walls))


if __name__ == "__main__":
    unittest.main()
