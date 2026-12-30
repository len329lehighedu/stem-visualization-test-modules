"""Layout validation and editing tests (AC7)."""
import unittest

import numpy as np

from engine import grid


class TestGrid(unittest.TestCase):
    def test_t_grid_01_presets_valid_and_invalid_rejected(self):
        """AC7: each preset validates; goal on wall, trap on goal, no path are rejected."""
        for name in grid.PRESET_NAMES:
            grid.validate_layout(grid.preset(name))
        base = grid.preset("open_room")
        cells = [list(r) for r in base.cells]
        cells[0][4] = grid.WALL
        bad = grid.Layout("bad", tuple(tuple(r) for r in cells), base.goal, base.trap, base.start)
        with self.assertRaises(ValueError):
            grid.validate_layout(bad)
        same = grid.Layout("same", base.cells, base.goal, base.goal, base.start)
        with self.assertRaises(ValueError):
            grid.validate_layout(same)
        walled = [[0, 0, 0], [1, 1, 1], [0, 0, 0]]
        walled[2][2] = grid.GOAL
        cut = grid.Layout("cut", tuple(tuple(r) for r in walled), (2, 2), (0, 0), (0, 0))
        with self.assertRaises(ValueError):
            grid.validate_layout(cut)

    def test_t_grid_02_apply_edit_moves_and_keeps_original(self):
        """AC7: apply_edit moves goal and walls; invalid edit leaves original unchanged."""
        layout = grid.preset("open_room")
        new = grid.apply_edit(layout, "wall", 1, 1)
        self.assertEqual(new.cells[1][1], grid.WALL)
        moved = grid.apply_edit(layout, "goal", 0, 3)
        self.assertEqual(moved.goal, (0, 3))
        before = layout.cells
        with self.assertRaises(ValueError):
            grid.apply_edit(layout, "goal", layout.trap[0], layout.trap[1])
        self.assertTrue(np.array_equal(layout.cells, before))

    def test_t_grid_03_walled_start_rejected(self):
        """AC7: a start fully walled in is rejected by validation, not a crash."""
        cells = ((0, 1, 0), (1, 1, 1), (0, 1, 2))
        layout = grid.Layout("boxed", cells, (2, 2), (0, 2), (0, 0))
        with self.assertRaises(ValueError):
            grid.validate_layout(layout)
