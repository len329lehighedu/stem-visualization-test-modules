"""Cross-tab connection: a weight edit on the Graph tab reaches the Walkthrough tab."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bokeh.models import Div, TextInput  # noqa: E402

from tabs.graph_tab import graph_tab_layout  # noqa: E402
from tabs.walkthrough_tab import walkthrough_tab_layout  # noqa: E402


def _all_text(layout):
    """Concatenate the text of every Div in a layout."""
    return " ".join(d.text for d in layout.select({"type": Div}) if d.text)


class TestGraphEditReachesWalkthrough(unittest.TestCase):
    def test_tc_cross_01_weight_edit_shows_in_walkthrough(self):
        """AC4,AC11: editing A-C to 7 on the Graph tab changes the shown path cost on the Walkthrough tab."""
        storage = {}
        walk_layout, walk_actions = walkthrough_tab_layout(None, storage)
        graph_layout, graph_actions = graph_tab_layout(None, storage)
        before = _all_text(walk_layout)
        self.assertIn("total cost 8", before)

        inputs = list(graph_layout.select({"type": TextInput}))
        edge = next(i for i in inputs if i.title.startswith("Edge"))
        weight = next(i for i in inputs if i.title.startswith("New"))
        edge.value = "A-C"
        weight.value = "7"
        graph_actions["apply_weight"]()

        walk_actions["refresh"]()
        after = _all_text(walk_layout)
        # A-C now costs 7: A-C-D-E-F = 7+2+1+3 = 13; A-B-E-F = 1+5+3 = 9 is cheaper.
        self.assertIn("total cost 9", after)
        self.assertNotIn("total cost 8", after)


if __name__ == "__main__":
    unittest.main()
