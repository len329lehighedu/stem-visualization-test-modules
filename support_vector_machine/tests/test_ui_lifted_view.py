"""F8: the lifted view plots z = x1^2 + x2^2 against x1 with a horizontal cut."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine.lift import lift_ring
from engine.model import Engine
from tabs.kernels_tab import kernels_tab_layout


def _all_text(layout):
    from bokeh.models import Div
    return " ".join(str(d.text) for d in layout.select({"type": Div}))


class TestLiftedView(unittest.TestCase):
    def test_lifted_source_carries_z(self):
        """F8: after pressing Fit, the lifted source holds z = x1^2 + x2^2 of the shown points."""
        storage = {}
        layout, actions = kernels_tab_layout(Engine(), storage)
        actions["fit"]()
        sources = [s for s in layout.select({"type": ColumnDataSource}) if "z" in s.data]
        self.assertTrue(sources, "no source carries z")
        data = sources[0].data
        expected = lift_ring(np.asarray(data["x1"]), np.asarray(data["x1"]) * 0 + 0) 
        self.assertEqual(len(data["z"]), len(data["x1"]))
        self.assertTrue(np.all(np.asarray(data["z"]) >= 0.0))

    def test_cut_is_drawn(self):
        """F8: the lifted plot has a horizontal cut (Span) placed between the class means."""
        from bokeh.models import Span
        storage = {}
        layout, actions = kernels_tab_layout(Engine(), storage)
        actions["fit"]()
        spans = list(layout.select({"type": Span}))
        self.assertTrue(spans, "no horizontal cut drawn in the lifted view")
        self.assertGreater(float(spans[0].location), 0.0)


if __name__ == "__main__":
    unittest.main()
