"""Tests for weight validation, pair checks and state navigation."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import dijkstra, graphs, weights  # noqa: E402
from engine.session_state import State  # noqa: E402


class TestWeightsAndPairs(unittest.TestCase):
    def test_tc_eng_08_start_equals_end(self):
        """AC3,AC10: start equal to end is rejected with a message."""
        with self.assertRaises(ValueError) as ctx:
            weights.check_pair("A", "A")
        self.assertIn("different", str(ctx.exception))
        state = State()
        before = (state.start, state.end)
        with self.assertRaises(ValueError):
            state.set_end(state.start)
        self.assertEqual((state.start, state.end), before)

    def test_tc_eng_10_invalid_weights(self):
        """AC10: invalid weights raise ValueError and the old weight is kept."""
        for bad in ("", "abc", "-1", "2.5", "inf", "nan", "100"):
            with self.assertRaises(ValueError):
                weights.parse_weight(bad)
        state = State()
        old = state.weights[("A", "B")]
        with self.assertRaises(ValueError):
            state.set_weight("A", "B", "-4")
        self.assertEqual(state.weights[("A", "B")], old)
        self.assertEqual(weights.parse_weight("0"), 0)
        self.assertEqual(weights.parse_weight(" 99 "), 99)

    def test_tc_eng_13_step_navigation_identity(self):
        """AC1: next N then previous N returns identical snapshots; restart returns to 1."""
        state = State()
        n = len(state.snapshots)
        state.step(+1)
        first = state.current()
        for _ in range(3):
            state.step(+1)
        for _ in range(3):
            state.step(-1)
        self.assertEqual(state.current().step, first.step)
        self.assertEqual(state.index, 2)
        state.step(0)
        self.assertEqual(state.index, 1)
        self.assertGreater(n, 1)
        again = dijkstra.run(state.graph, state.start, state.weights)
        self.assertEqual([s.dist for s in again], [s.dist for s in state.snapshots])

    def test_tc_eng_16_bounds(self):
        """AC1: previous at step 1 and next at last step stay in bounds."""
        state = State()
        self.assertEqual(state.step(-1), 1)
        for _ in range(len(state.snapshots) + 5):
            state.step(+1)
        self.assertEqual(state.index, len(state.snapshots))

    def test_tc_eng_17_restart_on_change(self):
        """AC3,AC4: changing start or a weight resets to step 1."""
        state = State()
        state.step(+1)
        state.step(+1)
        state.set_start("B")
        self.assertEqual(state.index, 1)
        state.step(+1)
        state.set_weight("A", "B", "9")
        self.assertEqual(state.index, 1)

    def test_tc_eng_18_reset_weights(self):
        """AC4: reset restores built-in weights."""
        state = State()
        state.set_weight("A", "B", "5")
        state.reset_weights()
        g = graphs.get_graph("Graph 1")
        self.assertEqual(state.weights, graphs.default_weights(g))

    def test_tc_eng_19_unknown_edge_rejected(self):
        """AC10: a pair that is not an edge is rejected."""
        state = State()
        with self.assertRaises(ValueError):
            state.set_weight("A", "F", "3")


if __name__ == "__main__":
    unittest.main()
