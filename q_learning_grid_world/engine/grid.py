"""Grid layouts: presets, validation and editing.

Cell codes: 0 empty, 1 wall, 2 goal, 3 trap. Actions: 0 up, 1 down, 2 left, 3 right.
"""
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

EMPTY, WALL, GOAL, TRAP = 0, 1, 2, 3
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
PRESET_NAMES = ("open_room", "corridor_trap", "two_routes", "maze")


@dataclass(frozen=True, eq=False)
class Layout:
    """An immutable grid: cell codes (H, W) as an int array, goal, trap and the default start.

    Fields can also be read mapping-style, layout["goal"], as the tests and the tabs do.
    """

    name: str
    cells: np.ndarray  # (H, W) int codes; treat as read-only, use array() for a copy
    goal: tuple
    trap: tuple
    start: tuple

    @property
    def height(self):
        return int(self.cells.shape[0])

    @property
    def width(self):
        return int(self.cells.shape[1])

    def array(self):
        """A writable copy of the cell codes."""
        return np.array(self.cells, dtype=int)

    def __getitem__(self, key):
        """Read a field by name: layout["cells"], layout["start"], layout["height"]."""
        if key not in ("name", "cells", "goal", "trap", "start", "height", "width"):
            raise KeyError(key)
        return getattr(self, key)


_PRESET_ROWS = {
    # Open room: goal in the far corner, trap near it, no internal walls.
    "open_room": (
        [".....", ".....", ".....", ".....", "....."],
        (0, 4), (2, 2), (4, 0),
    ),
    # Corridor trap: a short risky route passes the trap, a longer safe route goes around.
    "corridor_trap": (
        [".......", ".W.W...", ".W.W.W.", ".....W.", "W.W.W.W", ".......", "......."],
        (0, 6), (2, 2), (5, 0),
    ),
    "two_routes": (
        [".......", ".WWWWW.", ".......", "WWWWW.W", ".......", ".W.....", "......."],
        (6, 6), (2, 3), (0, 0),
    ),
    "maze": (
        [".......", ".W.W.W.", ".W...W.", ".WWW.W.", "...W...", "W.W.WWW", "......."],
        (6, 6), (1, 5), (6, 0),
    ),
}


def preset(name):
    """Return the named preset layout. Raises ValueError for an unknown name."""
    if name not in _PRESET_ROWS:
        raise ValueError(f"Unknown grid layout '{name}'.")
    rows, goal, trap, start = _PRESET_ROWS[name]
    cells = np.array([[WALL if ch == "W" else EMPTY for ch in row] for row in rows], dtype=int)
    cells[goal[0], goal[1]] = GOAL
    cells[trap[0], trap[1]] = TRAP
    layout = Layout(name=name, cells=cells, goal=goal, trap=trap, start=start)
    validate_layout(layout)
    return layout


def default_start(layout):
    """Return the preset default start cell of a layout."""
    return layout.start


def _find(arr, code):
    rows, cols = np.where(arr == code)
    return [(int(r), int(c)) for r, c in zip(rows, cols)]


def bfs_reachable(layout, start):
    """Return the set of cells reachable from start (independent helper for validation)."""
    arr = layout.array()
    h, w = arr.shape
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and arr[nr, nc] != WALL and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append((nr, nc))
    return seen


def validate_layout(layout):
    """Raise ValueError with a readable message if the layout is not usable."""
    arr = layout.array()
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("The grid must have at least 2 rows and 2 columns.")
    if arr.shape[0] > 7 or arr.shape[1] > 7:
        raise ValueError("The grid may be at most 7 by 7 cells.")
    if not np.isin(arr, (EMPTY, WALL, GOAL, TRAP)).all():
        raise ValueError("The grid contains an unknown cell type.")
    goals = _find(arr, GOAL)
    traps = _find(arr, TRAP)
    if len(goals) != 1:
        raise ValueError("The grid needs exactly one goal cell.")
    if len(traps) != 1:
        raise ValueError("The grid needs exactly one trap cell.")
    goal, trap = goals[0], traps[0]
    if tuple(layout.goal) != goal or tuple(layout.trap) != trap:
        raise ValueError("Goal and trap positions do not match the grid cells.")
    if goal == trap:
        raise ValueError("The goal and the trap must be different cells.")
    for name, cell in (("goal", goal), ("trap", trap), ("start", tuple(layout.start))):
        r, c = cell
        if not (0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]):
            raise ValueError(f"The {name} cell lies outside the grid.")
        if arr[r, c] == WALL:
            raise ValueError(f"The {name} cell is on a wall.")
    if tuple(layout.start) == goal or tuple(layout.start) == trap:
        raise ValueError("The start cell must differ from the goal and the trap.")
    if goal not in bfs_reachable(layout, tuple(layout.start)):
        raise ValueError("There is no path from the start to the goal.")


def apply_edit(layout, mode, row, col):
    """Return a new validated layout with one cell edited.

    mode is goal, trap or wall. Clicking a wall again clears it. Raises ValueError
    with a message on invalid edits; the caller keeps the old layout.
    """
    h, w = layout.height, layout.width
    if not (0 <= row < h and 0 <= col < w):
        raise ValueError("That cell is outside the grid.")
    if mode not in ("goal", "trap", "wall"):
        raise ValueError(f"Unknown edit mode '{mode}'.")
    arr = layout.array()
    goal, trap = tuple(layout.goal), tuple(layout.trap)
    cell = (row, col)
    if mode == "wall":
        if cell == goal or cell == trap:
            raise ValueError("Cannot put a wall on the goal or the trap; move them first.")
        if cell == tuple(layout.start):
            raise ValueError("Cannot put a wall on the start cell.")
        arr[row, col] = EMPTY if arr[row, col] == WALL else WALL
    elif mode == "goal":
        if arr[row, col] == WALL:
            raise ValueError("The goal cannot be placed on a wall.")
        if cell == trap:
            raise ValueError("The goal cannot be placed on the trap.")
        arr[goal[0], goal[1]] = EMPTY
        arr[row, col] = GOAL
        goal = cell
    else:
        if arr[row, col] == WALL:
            raise ValueError("The trap cannot be placed on a wall.")
        if cell == goal:
            raise ValueError("The trap cannot be placed on the goal.")
        arr[trap[0], trap[1]] = EMPTY
        arr[row, col] = TRAP
        trap = cell
    new = replace(layout, cells=arr, goal=goal, trap=trap)
    validate_layout(new)
    return new
