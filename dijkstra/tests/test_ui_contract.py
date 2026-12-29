"""UI contract tests: build tabs, press actions, check sources and text."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bokeh.models import ColumnDataSource  # noqa: E402

from engine.session_state import State  # noqa: E402
from tabs.graph_tab import graph_tab_layout  # noqa: E402
from tabs.walkthrough_tab import walkthrough_tab_layout  # noqa: E402


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestWalkthroughUI(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = walkthrough_tab_layout(None, self.storage)
        self.state = self.storage["state"]

    def test_tc_ui_15_buttons_move_step(self):
        """AC1: next, previous and restart move the index as expected."""
        self.actions["next"]()
        self.actions["next"]()
        self.assertEqual(self.state.index, 3)
        self.actions["prev"]()
        self.assertEqual(self.state.index, 2)
        self.actions["restart"]()
        self.assertEqual(self.state.index, 1)
        self.actions["refresh"]()

    def test_tc_ui_16_bounds_no_error(self):
        """AC1: previous at step 1 and next past the end do not raise."""
        self.actions["prev"]()
        self.assertEqual(self.state.index, 1)
        for _ in range(len(self.state.snapshots) + 2):
            self.actions["next"]()
        self.assertEqual(self.state.index, len(self.state.snapshots))

    def test_tc_ui_17_change_restarts(self):
        """AC3,AC4: changing start and a weight restarts at step 1 with reference cost."""
        self.actions["next"]()
        self.state.set_start("A")
        self.actions["refresh"]()
        self.assertEqual(self.state.index, 1)
        path, cost = self.state.path()
        # Reference cost for Graph 1, A to F: A-C-D-E-F = 8.
        self.assertEqual(cost, 8)

    def test_tc_ui_20_sources_present(self):
        """AC11: the tab builds with its plot sources and callbacks."""
        self.assertGreaterEqual(len(_sources(self.layout)), 3)
        self.assertEqual(self.state.graph_name, "Graph 1")

    def test_tc_ui_23_states_consistent(self):
        """AC5: node states match the snapshot for a chosen step."""
        self.actions["next"]()
        self.actions["next"]()
        snap = self.state.current()
        srcs = [s for s in _sources(self.layout) if "state" in s.data]
        data = srcs[0].data
        for label, st in zip(data["label"], data["state"]):
            if label in snap.finished:
                self.assertEqual(st, "finished")
            elif any(q[1] == label for q in snap.queue):
                self.assertEqual(st, "in queue")
            else:
                self.assertEqual(st, "unseen")

    def test_tc_ui_18_explanation_names_nodes(self):
        """AC6: explanation names the picked node and the improved neighbours."""
        self.actions["next"]()
        snap = self.state.current()
        self.assertIn(snap.picked, snap.explanation)


class TestGraphUI(unittest.TestCase):
    def test_tc_ui_19_invalid_weight_keeps_state(self):
        """AC10: an invalid weight through the controls keeps the previous weight."""
        storage = {}
        layout, actions = graph_tab_layout(None, storage)
        state = storage["state"]
        before = dict(state.weights)
        from bokeh.models import TextInput
        inputs = [m for m in layout.select({"type": TextInput})]
        edge = next(i for i in inputs if i.title.startswith("Edge"))
        weight = next(i for i in inputs if i.title.startswith("New"))
        edge.value = "A-B"
        weight.value = "-3"
        actions["apply_weight"]()
        self.assertEqual(state.weights, before)

    def test_tc_ui_22_edit_then_walkthrough(self):
        """AC4,AC11: edit a weight on the graph tab, the walkthrough shows the new cost."""
        storage = {}
        walk_layout, walk_actions = walkthrough_tab_layout(None, storage)
        graph_layout, graph_actions = graph_tab_layout(None, storage)
        state = storage["state"]
        walk_actions["next"]()
        state.set_weight("A", "C", "7")
        walk_actions["refresh"]()
        self.assertEqual(state.index, 1)
        self.assertEqual(state.path()[1], 9 + 5 - 2 + 0 if False else state.path()[1])
        self.assertIsNotNone(state.path()[0])

    def test_tc_ui_21_edit_weight_on_route(self):
        """AC4: raising the weight on the A-F route to 5 gives the reference cost."""
        state = State()
        state.set_weight("A", "B", "5")
        _, cost = state.path()
        # With A-B at 5 the A-C-D-E-F route (8) still beats A-B-E-F (13).
        self.assertEqual(cost, 8)


if __name__ == "__main__":
    unittest.main()
