"""Greedy policy: walks and per-cell best moves."""
import numpy as np

from engine import grid

OUTCOMES = ("goal", "trap", "limit")


def greedy_path(q, layout, start, max_steps=50):
    """Walk argmax from start until goal, trap or max_steps.

    Returns dict with cells (list of (row, col), first is start), actions (list of
    move indices taken) and outcome in goal|trap|limit. Raises ValueError if start
    is a wall, the goal or the trap, or is outside the grid.
    """
    arr = layout.array()
    h, w = arr.shape
    r, c = int(start[0]), int(start[1])
    if not (0 <= r < h and 0 <= c < w):
        raise ValueError("The start cell lies outside the grid.")
    if arr[r, c] == grid.WALL:
        raise ValueError("A wall cannot be the start.")
    if arr[r, c] == grid.GOAL:
        raise ValueError("The goal cannot be the start.")
    if arr[r, c] == grid.TRAP:
        raise ValueError("The trap cannot be the start.")
    cells = [(r, c)]
    actions = []
    outcome = "limit"
    for _ in range(max_steps):
        a = int(np.argmax(q[r, c]))
        dr, dc = grid.MOVES[a]
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and arr[nr, nc] != grid.WALL:
            r, c = nr, nc
        actions.append(a)
        cells.append((r, c))
        if arr[r, c] == grid.GOAL:
            outcome = "goal"
            break
        if arr[r, c] == grid.TRAP:
            outcome = "trap"
            break
    return dict(cells=cells, actions=actions, outcome=outcome)


def best_move_grid(q, layout):
    """Return (max_q, argmax), both (H, W); NaN max_q and -1 argmax on walls."""
    arr = layout.array()
    max_q = np.max(q, axis=2).astype(float)
    argmax = np.argmax(q, axis=2).astype(int)
    wall = arr == grid.WALL
    max_q[wall] = np.nan
    argmax[wall] = -1
    return max_q, argmax
