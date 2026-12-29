"""Per-session walkthrough state: graph, start, end, weights and snapshots.

Any change of graph, start, end or weight rebuilds the snapshot list and
resets the step index to 1.
"""

from engine import dijkstra, graphs, weights as wmod


class State:
    """Mutable record for one browser session."""

    def __init__(self, graph_name: str = "Graph 1", start: str = "A", end: str = "F"):
        self.graph_name = graph_name
        self.graph = graphs.get_graph(graph_name)
        self.start = start
        self.end = end
        self.weights = graphs.default_weights(self.graph)
        self.index = 1
        self.snapshots = []
        self.predict_mode = True
        self.last_message = ""
        self._rebuild()

    def _rebuild(self):
        self.snapshots = dijkstra.run(self.graph, self.start, self.weights)
        self.index = 1

    # Navigation -----------------------------------------------------------
    def step(self, delta: int) -> int:
        """Move the index: +1 next, -1 previous, 0 restart to step 1.

        Returns the new index, clamped to 1..len(snapshots).
        """
        if delta == 0:
            self.index = 1
        else:
            self.index = min(max(self.index + delta, 1), len(self.snapshots))
        return self.index

    def current(self):
        """Return the snapshot at the current index."""
        return self.snapshots[self.index - 1]

    def final(self):
        """Return the last snapshot of the run."""
        return self.snapshots[-1]

    def path(self):
        """Return (path, cost) from start to end on the final snapshot."""
        return dijkstra.path_to(self.final(), self.start, self.end)

    # Changes that restart the run -----------------------------------------
    def set_graph(self, name: str):
        """Select a built-in graph; resets weights and the run."""
        self.graph_name = name
        self.graph = graphs.get_graph(name)
        labels = self.graph.nodes
        if self.start not in labels:
            self.start = labels[0]
        if self.end not in labels or self.end == self.start:
            self.end = labels[-1] if labels[-1] != self.start else labels[-2]
        self.weights = graphs.default_weights(self.graph)
        self._rebuild()

    def set_start(self, node: str):
        """Choose the start node; rebuilds the run."""
        if node not in self.graph.nodes:
            raise ValueError(f"'{node}' is not a node of {self.graph_name}.")
        wmod.check_pair(node, self.end)
        self.start = node
        self._rebuild()

    def set_end(self, node: str):
        """Choose the end node; does not change the run's steps."""
        if node not in self.graph.nodes:
            raise ValueError(f"'{node}' is not a node of {self.graph_name}.")
        wmod.check_pair(self.start, node)
        self.end = node

    def set_weight(self, u: str, v: str, value) -> int:
        """Set one edge weight from text or int; rebuilds the run on success.

        Raises:
            ValueError: If the pair is not an edge or the weight is invalid;
                the previous weight is kept.
        """
        key = tuple(sorted((u, v)))
        if key not in self.weights:
            raise ValueError(f"{u}-{v} is not an edge of {self.graph_name}.")
        new = wmod.parse_weight(value)
        self.weights[key] = new
        self._rebuild()
        return new

    def reset_weights(self):
        """Restore the built-in weights and restart the run."""
        self.weights = graphs.default_weights(self.graph)
        self._rebuild()
