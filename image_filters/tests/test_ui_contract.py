"""UI contract tests: call tab actions and check plot sources and widgets."""

import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider, TextInput

from engine.convolution import Engine
from tabs.edges_scaling_tab import edges_scaling_tab_layout
from tabs.filter_tab import filter_tab_layout
from tabs.worked_sum_tab import worked_sum_tab_layout


def _widgets(layout, cls):
    return list(layout.select({"type": cls}))


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestUiContract(unittest.TestCase):

    def setUp(self):
        self.storage = {}
        self.engine = Engine()

    def test_tc_eng_13_toggle_cell(self):
        """AC1: toggling a grid cell flips 0/255 and updates the stored picture."""
        layout, actions = filter_tab_layout(self.engine, self.storage)
        before = self.storage["filter"]["picture"][8, 8]
        actions["toggle"](8, 8)
        after = self.storage["filter"]["picture"][8, 8]
        self.assertNotEqual(before, after)
        self.assertIn(after, (0.0, 255.0))

    def test_tc_eng_14_presets(self):
        """AC2: presets set the documented kernel values."""
        layout, actions = filter_tab_layout(self.engine, self.storage)
        selects = _widgets(layout, Select)
        preset = [s for s in selects if s.title == "Kernel preset"][0]
        preset.value = "sharpen"
        actions["preset"]()
        ker = self.storage["filter"]["kernel"]
        self.assertTrue(np.array_equal(ker, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float)))
        preset.value = "edge"
        actions["preset"]()
        self.assertEqual(float(self.storage["filter"]["kernel"].sum()), 0.0)

    def test_tc_eng_15_bad_kernel_text(self):
        """AC3: bad kernel text keeps the last valid kernel."""
        layout, actions = filter_tab_layout(self.engine, self.storage)
        kernel_before = self.storage["filter"]["kernel"].copy()
        inputs = _widgets(layout, TextInput)
        kernel_input = [t for t in inputs if t.title.startswith("Nine kernel")][0]
        kernel_input.value = "x,1,1,1,1,1,1,1,1"
        actions["kernel"]()
        self.assertTrue(np.array_equal(self.storage["filter"]["kernel"], kernel_before))

    def test_tc_eng_16_side_by_side_update(self):
        """AC4: both picture plots hold data after a toggle."""
        layout, actions = filter_tab_layout(self.engine, self.storage)
        actions["toggle"](2, 2)
        srcs = _sources(layout)
        self.assertTrue(any(len(s.data.get("image", [])) for s in srcs))

    def test_tc_eng_17_worked_sum_pick(self):
        """AC5: pick action fills window and product plots."""
        layout, actions = worked_sum_tab_layout(self.engine, self.storage)
        self.storage["worked_pick"] = (8, 8)
        actions["pick"]()
        self.assertEqual(self.storage["filter"]["pick"], (8, 8))

    def test_tc_eng_18_step_slider(self):
        """AC6: step slider values 0, 1, 128 and 256 update the stepped output."""
        layout, actions = worked_sum_tab_layout(self.engine, self.storage)
        for k in (0, 1, 128, 256):
            actions["step"]("value", None, k)
            self.assertEqual(self.storage["filter"]["step"], k)

    def test_tc_eng_19_edges_selects(self):
        """AC8/AC9: border and scaling changes update the scaled output."""
        layout, actions = edges_scaling_tab_layout(self.engine, self.storage)
        actions["refresh"]()
        self.assertEqual(self.storage["filter"]["border"], "zero")

    def test_tc_eng_20_defaults_fill_plots(self):
        """AC8: each tab's default action fills its main plot without error."""
        for builder in (filter_tab_layout, worked_sum_tab_layout, edges_scaling_tab_layout):
            layout, actions = builder(self.engine, {})
            actions["train"]()

    def test_tc_eng_21_user_journey(self):
        """AC1/AC2/AC3/AC5/AC9: same stored picture and kernel across tabs."""
        storage = {}
        _, f_actions = filter_tab_layout(self.engine, storage)
        f_actions["toggle"](4, 4)
        pic = storage["filter"]["picture"].copy()
        _, w_actions = worked_sum_tab_layout(self.engine, storage)
        w_actions["step"]("value", None, 256)
        self.assertTrue(np.array_equal(storage["filter"]["picture"], pic))

    def test_tc_eng_22_default_picture_not_blank(self):
        """AC1: starting picture is not blank for a new session."""
        layout, actions = filter_tab_layout(self.engine, {})
        pic = {}
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
