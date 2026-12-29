"""Heap-based Dijkstra with a fixed (distance, node index) tie-break.

Each run records one snapshot per step so the UI only moves an index.
The update rule is d[v] = min(d[v], d[u] + w): a distance is replaced only
when the new route is strictly shorter; ties keep the old predecessor.
"""

import heapq
from dataclasses import dataclass, field

INF = None  # Infinity is represented by None in stored tables.


@dataclass
class Snapshot:
    """State of the algorithm after one step.

    Attributes:
        step: 1-based step number; step 1 is the initial state.
        picked: Node finalised at this step (None for the initial state).
        dist: Tentative distance per node (None means infinity).
        pred: Predecessor per node (None if none).
        queue: Live queue entries as (distance, node) in pop order.
        finished: Frozenset of finalised nodes.
        relaxed: List of (u, v, old, new, changed) for edges checked this step.
        explanation: One sentence describing the step.
    """

    step: int
    picked: object
    dist: dict
    pred: dict
    queue: list
    finished: frozenset
    relaxed: list = field(default_factory=list)
    explanation: str = ""


def _adjacency(nodes, weights):
    adj = {n: [] for n in nodes}
    for (a, b), w in weights.items():
        adj[a].append((b, w))
        adj[b].append((a, w))
    return adj


def run(graph, start, weights):
    """Run Dijkstra from start and return one snapshot per step.

    Args:
        graph: A graphs.Graph.
        start: Start node label.
        weights: Dict keyed by sorted (u, v) pair with integer weights 0..99.

    Returns:
        List of Snapshot objects; the first is the initial state.

    Raises:
        ValueError: If start is not a node of the graph.
    """
    nodes = list(graph.nodes)
    if start not in nodes:
        raise ValueError(f"Start node '{start}' is not in the graph.")
    index = {n: i for i, n in enumerate(nodes)}
    adj = _adjacency(nodes, weights)

    dist = {n: INF for n in nodes}
    pred = {n: None for n in nodes}
    dist[start] = 0
    heap = [(0, index[start], start)]
    finished = set()
    snaps = []

    snaps.append(Snapshot(
        step=1, picked=None, dist=dict(dist), pred=dict(pred),
        queue=_live_queue(heap, finished, index), finished=frozenset(),
        relaxed=[],
        explanation=f"Start at {start}: its distance is 0, all others are infinite.",
    ))

    while heap:
        d, _, u = heapq.heappop(heap)
        if u in finished or d != dist[u]:
            continue  # stale entry
        finished.add(u)
        relaxed = []
        improved = []
        for v, w in sorted(adj[u], key=lambda item: index[item[0]]):
            if v in finished:
                continue
            new = d + w
            old = dist[v]
            changed = old is None or new < old
            relaxed.append((u, v, old, new, changed))
            if changed:
                dist[v] = new
                pred[v] = u
                heapq.heappush(heap, (new, index[v], v))
                improved.append(v)
        if improved:
            names = ", ".join(improved)
            text = (f"Pick {u} (smallest tentative distance {d}); "
                    f"improve neighbours {names}.")
        else:
            text = (f"Pick {u} (distance {d}); no neighbour gets a strictly "
                    f"shorter route, so their predecessors stay the same.")
        snaps.append(Snapshot(
            step=len(snaps) + 1, picked=u, dist=dict(dist), pred=dict(pred),
            queue=_live_queue(heap, finished, index),
            finished=frozenset(finished), relaxed=relaxed, explanation=text,
        ))
    return snaps


def _live_queue(heap, finished, index):
    live = [(d, n) for d, _, n in heap if n not in finished]
    live.sort(key=lambda item: (item[0], index[item[1]]))
    # Drop duplicate entries for the same node keeping the smallest distance.
    seen = set()
    result = []
    for d, n in live:
        if n not in seen:
            seen.add(n)
            result.append((d, n))
    return result


def path_to(snapshot_final, start, end):
    """Read the shortest path from start to end through predecessor links.

    Returns:
        (path, cost) where path is a list of labels from start to end and cost
        is the total weight, or (None, None) if end is unreachable.
    """
    dist = snapshot_final.dist
    if dist.get(end) is None:
        return None, None
    path = [end]
    node = end
    while node != start:
        node = snapshot_final.pred[node]
        if node is None:
            return None, None
        path.append(node)
    path.reverse()
    return path, dist[end]


def predict_ok(snapshot, clicked) -> bool:
    """True when clicked equals the queue top under (distance, index) tie-break."""
    if not snapshot.queue:
        return False
    return clicked == snapshot.queue[0][1]
