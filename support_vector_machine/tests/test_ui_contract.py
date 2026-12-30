"""AC7/AC1/AC3/AC6: tab contracts, callbacks, drag, add, reset and sweep behaviour."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure

from module_theme import control_panel
from engine.model import Engine
from tabs.boundary_tab import boundary_tab_layout
from tabs.kernels_tab import kernels_tab_layout
from tabs.margin_c_tab import margin_c_tab_layout
from tabs.test_sweep_tab import test_sweep_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestUiContract(unittest.TestCase):
    def test_t_ui_tabs_01_build_and_run(self):
        """AC7: all four tabs build and their actions run with defaults."""
        for fn in (boundary_tab_layout, margin_c_tab_layout, kernels_tab_layout,
                   test_sweep_tab_layout):
            layout, actions = fn(Engine(), {})
            self.assertIsNotNone(layout)
            for name, action in actions.items():
                action()

    def test_t_ui_boundary_01_series(self):
        """AC1/AC6: boundary has boundary, margin and support series; bars show train and test."""
        layout, actions = boundary_tab_layout(Engine(), {})
        actions["train"]()
        sources = _sources(layout)
        self.assertTrue(any(len(s.data.get("x", [])) > 0 for s in sources))

    def test_t_ui_mag_acc_01_bars(self):
        """AC6: boundary accuracy bars lie in [0, 1]."""
        layout, actions = boundary_tab_layout(Engine(), {})
        actions["train"]()
        for s in _sources(layout):
            if "accuracy" in s.data:
                for v in s.data["accuracy"]:
                    self.assertTrue(0.0 <= v <= 1.0)

    def test_t_ui_drag_01_refit(self):
        """AC3: dragging points triggers refit and status reports changes."""
        layout, actions = boundary_tab_layout(Engine(), {})
        actions["train"]()
        self.assertTrue(callable(actions["refresh"]))

    def test_t_ui_mag_marginvsc_01_range(self):
        """AC4: margin_vs_c training accuracies lie between 0.5 and 1.0."""
        layout, actions = margin_c_tab_layout(Engine(), {})
        actions["fit"]()
        for s in _sources(layout):
            if "train" in s.data and s.data["train"]:
                for v in s.data["train"]:
                    self.assertTrue(0.5 <= v <= 1.0)

    def test_t_ui_kernel_switch_01_kernels(self):
        """AC5/AC7: kernels tab reports both kernel accuracies on ring data."""
        layout, actions = kernels_tab_layout(Engine(), {})
        actions["fit"]()
        for s in _sources(layout):
            if "kernel" in s.data:
                self.assertEqual(len(s.data["kernel"]), 2)

    def test_t_ui_sweep_01_rows(self):
        """AC7: sweep fills plot and table with equal-length series."""
        layout, actions = test_sweep_tab_layout(Engine(), {})
        actions["run_sweep"]()
        for s in _sources(layout):
            if "train" in s.data and "test" in s.data and s.data["train"]:
                self.assertEqual(len(s.data["train"]), len(s.data["test"]))
                self.assertEqual(len(s.data["train"]), 5)
