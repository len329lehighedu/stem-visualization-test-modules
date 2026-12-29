"""Flow test: fit on the Train tab, then compare on the NN vs SINDy tab, as a person would."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine.model import Engine
from tabs.train_tab import train_tab_layout
from tabs.nn_compare_tab import nn_compare_tab_layout


def _comparison_source(layout):
    """The data source of the fit plot: it holds the SINDy and network fits next to the data."""
    for src in layout.select({"type": ColumnDataSource}):
        if "sindy" in src.data and "net" in src.data and "obs" in src.data:
            return src
    return None


class TestNNCompareFlow(unittest.TestCase):
    def test_flow_fit_then_compare_shows_both_models(self):
        """AC2: Train-tab fit followed by Fit both and forecast shows the comparison result."""
        engine = Engine()
        storage = {"runs": {}, "order": [], "upload": None}
        _train_layout, train_actions = train_tab_layout(engine, storage)
        nn_layout, nn_actions = nn_compare_tab_layout(engine, storage)
        # Press Fit on the Train tab through its own action, then open the NN tab and press its button.
        train_actions["fit"]()
        nn_actions["refresh"]()
        nn_actions["run_compare"]()
        src = _comparison_source(nn_layout)
        self.assertIsNotNone(src)
        self.assertGreater(len(src.data["t"]), 0)
        self.assertEqual(len(src.data["sindy"]), len(src.data["t"]))
        self.assertEqual(len(src.data["net"]), len(src.data["t"]))
        self.assertTrue(np.all(np.isfinite(np.asarray(src.data["net"], dtype=float))))


if __name__ == "__main__":
    unittest.main()
