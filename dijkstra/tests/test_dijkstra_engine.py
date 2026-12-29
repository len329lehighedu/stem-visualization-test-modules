"""Engine tests: hand traces, invariants, scipy oracle and brute force."""

import itertools
import os
import sys
import unittest

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import dijkstra, graphs  # noqa: E402


def _brute_min_cost(graph, weights, start, end):
    """Minimum cost over all simple paths by depth-first enumeration."""
    adj = {n: [] for n in graph.nodes}
    for (a, b), w in weights.items():
        adj[a].append((b, w))
        adj[b].append((a, w))
    best = [None]

    def dfs(node, visited, cost):
        if node == end:
            if best[0] is None or cost < best[0]:
                best[0] = cost
            return
        for nb, w in adj[node]:
            if nb not in visited:
                dfs(nb, visited | {nb}, cost + w)
    dfs(start, {start}, 0)
    return best[0]


def _scipy_dist(graph, weights, start):
    """Distances from scipy csgraph on a sparse matrix (keeps zero weights)."""
    idx = {n: i for i, n in enumerate(graph.nodes)}
    n = len(graph.nodes)
    rows, cols, data = [], [], []
    for (a, b), w in weights.items():
        rows += [idx[a], idx[b]]
        cols += [idx[b], idx[a]]
        data += [w + 1e-9, w + 1e-9]  # epsilon keeps explicit zeros as entries
    mat = csr_matrix((data, (rows, cols)), shape=(n, n))
    dist = sp_dijkstra(mat, directed=True, indices=idx[start])
    out = {}
    for lab, i in idx.items():
        d = dist[i]
        out[lab] = None if np.isinf(d) else int(round(d))
    return out


class TestHandTrace(unittest.TestCase):
    def test_tc_eng_01_graph1_trace(self):
        """AC2: Trace Graph 1 from start A: queue and distances match the hand trace."""
        g = graphs.get_graph("Graph 1")
        snaps = dijkstra.run(g, "A", graphs.default_weights(g))
        # Hand trace: A(0); pick A -> B=1, C=2; pick B -> D=8, E=6; pick C -> D=4.
        self.assertEqual(snaps[1].picked, "A")
        self.assertEqual(snaps[1].dist["B"], 1)
        self.assertEqual(snaps[1].dist["C"], 2)
        self.assertEqual([n for _, n in snaps[1].queue], ["B", "C"])
        self.assertEqual(snaps[2].picked, "B")
        self.assertEqual(snaps[2].dist["E"], 6)
        self.assertEqual(snaps[2].dist["D"], 8)
        self.assertEqual(snaps[3].picked, "C")
        self.assertEqual(snaps[3].dist["D"], 4)
        self.assertEqual(snaps[3].pred["D"], "C")
        final = snaps[-1]
        # Shortest A-F is A-C-D-E-F = 2+2+1+3 = 8 (A-B-E-F = 9 is longer).
        self.assertEqual(final.dist["F"], 8)


class TestTraps(unittest.TestCase):
    def test_tc_eng_02_nearest_neighbour_trap(self):
        """AC2,AC7: In Graph 1 the node picked after A is B (nearest) and C is finalised before E."""
        g = graphs.get_graph("Graph 1")
        snaps = dijkstra.run(g, "A", graphs.default_weights(g))
        order = [s.picked for s in snaps[1:]]
        self.assertEqual(order[0], "A")
        self.assertLess(order.index("C"), order.index("E"))
        self.assertIn("smallest tentative distance", snaps[2].explanation)

    def test_tc_eng_03_graph2_first_path_not_shortest(self):
        """AC7,AC8: In Graph 2 the route A-B-F is replaced by the shorter A-C-D-F."""
        g = graphs.get_graph("Graph 2")
        snaps = dijkstra.run(g, "A", graphs.default_weights(g))
        first_f = next(s for s in snaps if s.dist["F"] is not None)
        self.assertEqual(first_f.dist["F"], 7)
        self.assertEqual(snaps[-1].dist["F"], 6)
        path, cost = dijkstra.path_to(snaps[-1], "A", "F")
        self.assertEqual(path, ["A", "C", "D", "F"])
        self.assertEqual(cost, 6)

    def test_tc_eng_04_tie_keeps_predecessor(self):
        """AC7: Two equal routes to a node keep the first predecessor."""
        g = graphs.Graph(name="tie", nodes=("A", "B", "C", "D"),
                         edges=(("A", "B", 1), ("A", "C", 1), ("B", "D", 2), ("C", "D", 2)))
        snaps = dijkstra.run(g, "A", graphs.default_weights(g))
        self.assertEqual(snaps[-1].dist["D"], 3)
        self.assertEqual(snaps[-1].pred["D"], "B")
        tie_rows = [r for s in snaps for r in s.relaxed if r[1] == "D" and not r[4]]
        self.assertTrue(tie_rows)


class TestInvariants(unittest.TestCase):
    def test_tc_eng_05_finished_never_changes(self):
        """AC2,AC5: Finished nodes never change distance across steps."""
        for name in graphs.GRAPHS:
            g = graphs.get_graph(name)
            for start in g.nodes:
                snaps = dijkstra.run(g, start, graphs.default_weights(g))
                for a, b in zip(snaps, snaps[1:]):
                    for n in a.finished:
                        self.assertEqual(a.dist[n], b.dist[n])
                    self.assertEqual(b.picked not in a.finished, True)

    def test_tc_eng_06_path_readback(self):
        """AC8: Path starts at start, ends at end, uses edges, cost equals distance."""
        for name in graphs.GRAPHS:
            g = graphs.get_graph(name)
            w = graphs.default_weights(g)
            for start, end in itertools.permutations(g.nodes, 2):
                snaps = dijkstra.run(g, start, w)
                path, cost = dijkstra.path_to(snaps[-1], start, end)
                if path is None:
                    continue
                self.assertEqual(path[0], start)
                self.assertEqual(path[-1], end)
                total = sum(w[tuple(sorted(p))] for p in zip(path[:-1], path[1:]))
                self.assertEqual(total, cost)

    def test_tc_eng_07_all_pairs_match_reference(self):
        """AC3: Every ordered pair on each built-in graph matches brute force."""
        for name in graphs.GRAPHS:
            g = graphs.get_graph(name)
            w = graphs.default_weights(g)
            for start, end in itertools.permutations(g.nodes, 2):
                snaps = dijkstra.run(g, start, w)
                _, cost = dijkstra.path_to(snaps[-1], start, end)
                self.assertEqual(cost, _brute_min_cost(g, w, start, end))

    def test_tc_eng_09_edit_each_weight(self):
        """AC4: After editing each single weight, final cost equals brute force."""
        for name in graphs.GRAPHS:
            g = graphs.get_graph(name)
            for key in graphs.default_weights(g):
                for new in (1, 6):
                    w = graphs.default_weights(g)
                    w[key] = new
                    snaps = dijkstra.run(g, "A", w)
                    target = [n for n in g.nodes if n != "A" and n != g.unreachable][-1]
                    _, cost = dijkstra.path_to(snaps[-1], "A", target)
                    self.assertEqual(cost, _brute_min_cost(g, w, "A", target))

    def test_tc_eng_11_zero_weight_brute_force(self):
        """AC4: Zero-weight edge is handled and checked against brute force."""
        g = graphs.Graph(name="z", nodes=("A", "B", "C", "D", "E", "F"),
                         edges=(("A", "B", 0), ("B", "C", 3), ("A", "D", 2),
                                ("D", "C", 2), ("C", "E", 1), ("E", "F", 4)))
        w = graphs.default_weights(g)
        snaps = dijkstra.run(g, "A", w)
        _, cost = dijkstra.path_to(snaps[-1], "A", "C")
        self.assertEqual(cost, 3)
        self.assertEqual(cost, _brute_min_cost(g, w, "A", "C"))

    def test_tc_eng_12_unreachable(self):
        """AC8,AC3: Unreachable node keeps infinity; path is None; no exception."""
        g = graphs.get_graph("Graph 3")
        snaps = dijkstra.run(g, "A", graphs.default_weights(g))
        self.assertIsNone(snaps[-1].dist["G"])
        self.assertEqual(dijkstra.path_to(snaps[-1], "A", "G"), (None, None))

    def test_tc_eng_14_predict_tie_break(self):
        """AC9: predict_ok accepts only the queue top under (distance, index) order."""
        g = graphs.get_graph("Graph 1")
        snap = dijkstra.run(g, "A", graphs.default_weights(g))[1]
        top = snap.queue[0][1]
        self.assertTrue(dijkstra.predict_ok(snap, top))
        for n in g.nodes:
            if n != top:
                self.assertFalse(dijkstra.predict_ok(snap, n))

    def test_scipy_oracle_built_in_and_random(self):
        """AC2,AC4,AC7,AC8: distances equal scipy csgraph on built-in and 200 random graphs."""
        for name in graphs.GRAPHS:
            g = graphs.get_graph(name)
            w = graphs.default_weights(g)
            for start in g.nodes:
                snaps = dijkstra.run(g, start, w)
                ref = _scipy_dist(g, w, start)
                self.assertEqual(snaps[-1].dist, ref)
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = int(rng.integers(6, 9))
            nodes = tuple("ABCDEFGH"[:n])
            edges = []
            for i in range(1, n):
                edges.append((nodes[int(rng.integers(0, i))], nodes[i], int(rng.integers(1, 21))))
            for _ in range(n):
                a, b = rng.choice(n, 2, replace=False)
                if not any({nodes[a], nodes[b]} == {x, y} for x, y, _ in edges):
                    edges.append((nodes[a], nodes[b], int(rng.integers(1, 21))))
            g = graphs.Graph(name="rand", nodes=nodes, edges=tuple(edges))
            w = graphs.default_weights(g)
            start = nodes[0]
            snaps = dijkstra.run(g, start, w)
            self.assertEqual(snaps[-1].dist, _scipy_dist(g, w, start))


if __name__ == "__main__":
    unittest.main()
