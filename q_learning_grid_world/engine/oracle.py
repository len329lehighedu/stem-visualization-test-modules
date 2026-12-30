"""Independent shortest-path oracle (does not use the training code)."""
from collections import deque

from engine import grid


def bfs_length(layout, start):
    """Return the fewest moves from start to the goal, or None if unreachable.

    The trap ends an episode in the learner, so a route through the trap is not a
    route to the goal: the trap is blocked here, as walls are.
    """
    arr = layout.array()
    h, w = arr.shape
    start = (int(start[0]), int(start[1]))
    dist = {start: 0}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        if arr[r, c] == grid.GOAL:
            return dist[(r, c)]
        for dr, dc in grid.MOVES:
            nr, nc = r + dr, c + dc
            blocked = arr[nr, nc] in (grid.WALL, grid.TRAP) if 0 <= nr < h and 0 <= nc < w else True
            if not blocked and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                queue.append((nr, nc))
    return None
