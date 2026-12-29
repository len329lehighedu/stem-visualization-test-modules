"""Built-in undirected weighted graphs with fixed node labels.

Nodes are single letters in fixed order; the order gives the tie-break index.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Graph:
    """An undirected weighted graph.

    Attributes:
        name: Display name, e.g. 'Graph 1'.
        nodes: Node labels in fixed index order.
        edges: Undirected edges as (u, v, w) with integer weights.
        unreachable: Label of the deliberately unreachable node, or None.
    """

    name: str
    nodes: tuple
    edges: tuple
    unreachable: object = None


# Graph 1: 6 nodes. Nearest neighbour of A is B (weight 1), but the route
# A-C-D (2+2=4) beats A-B-E (1+5=6); A-E is direct with weight 7. The
# nearest-neighbour trap: after A, B is nearest, but C is finalised next.
GRAPH_1 = Graph(
    name="Graph 1",
    nodes=("A", "B", "C", "D", "E", "F"),
    edges=(
        ("A", "B", 1),
        ("A", "C", 2),
        ("B", "D", 7),
        ("C", "D", 2),
        ("B", "E", 5),
        ("D", "E", 1),
        ("E", "F", 3),
        ("D", "F", 8),
    ),
)

# Graph 2: 8 nodes. The first route found to F goes A-B-F (1+6=7) but the
# shorter A-C-D-F (2+2+2=6) is found later and replaces it.
GRAPH_2 = Graph(
    name="Graph 2",
    nodes=("A", "B", "C", "D", "E", "F", "G", "H"),
    edges=(
        ("A", "B", 1),
        ("A", "C", 2),
        ("B", "F", 6),
        ("C", "D", 2),
        ("D", "F", 2),
        ("B", "E", 3),
        ("E", "G", 4),
        ("G", "H", 2),
        ("D", "H", 9),
        ("F", "H", 5),
    ),
)

# Graph 3: 7 nodes; G is deliberately unreachable (no edges).
GRAPH_3 = Graph(
    name="Graph 3",
    nodes=("A", "B", "C", "D", "E", "F", "G"),
    edges=(
        ("A", "B", 4),
        ("A", "C", 1),
        ("C", "D", 3),
        ("B", "D", 2),
        ("D", "E", 5),
        ("E", "F", 2),
        ("C", "F", 9),
    ),
    unreachable="G",
)

GRAPHS = {"Graph 1": GRAPH_1, "Graph 2": GRAPH_2, "Graph 3": GRAPH_3}


def get_graph(name: str) -> Graph:
    """Return the built-in graph called name.

    Raises:
        ValueError: If name is not a built-in graph.
    """
    if name not in GRAPHS:
        raise ValueError(f"Unknown graph '{name}'.")
    return GRAPHS[name]


def default_weights(graph: Graph) -> dict:
    """Return the built-in weights keyed by sorted node pair."""
    return {tuple(sorted((u, v))): w for u, v, w in graph.edges}
