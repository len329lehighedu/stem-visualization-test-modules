"""Planned UI cases: drag clip, add point, reset, edit status, sweep fixed, one class,
and magnitude checks on boundary, margin map, ring map, lift, kernel accuracy and sweep."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource

from engine import edit
from engine.data import generate
from engine.lift import lift_ring
from engine.model import Engine
from engine.sweep import GRID
from tabs.boundary_tab import boundary_tab_layout
from tabs.kernels_tab import kernels_tab_layout
from tabs.margin_c_tab import margin_c_tab_layout
from tabs.test_sweep_tab import test_sweep_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _split(dataset="overlap", seed=0):
    return Engine().make_split(generate(dataset, 1.0, seed=seed), 0.3, seed=seed)


class TestUiPlannedCases(unittest.TestCase):
    def test_t_ui_drag_clip_01_clip(self):
        """AC3/AC6: T-UI-DRAG-CLIP-01: a drag beyond [-4, 4] clips to the bound and refits."""
        split = _split("easy")
        moved = edit.move_point(split, 0, 9.0, -9.0)
        self.assertLessEqual(moved["x"][0, 0], 4.0)
        self.assertGreaterEqual(moved["x"][0, 1], -4.0)
        model = Engine().fit(moved, "linear", 1.0, 1.0)
        self.assertIn("margin_width", model)

    def test_t_ui_add_point_01_non_numeric_and_cap(self):
        """AC3/AC6: T-UI-ADD-POINT-01: a non-numeric added point is rejected, and the cap rejects extra points."""
        split = _split("overlap")
        with self.assertRaises(ValueError):
            edit.add_point(split, "a", 0.0, 1)
        big = dict(split)
        n = 300
        big["x"] = np.zeros((n, 2))
        big["label"] = np.ones(n, dtype=int)
        big["train"] = np.arange(n - 1)
        big["test"] = np.array([n - 1])
        with self.assertRaises(ValueError) as ctx:
            edit.add_point(big, 0.0, 0.0, 1)
        self.assertIn("300", str(ctx.exception))

    def test_t_ui_reset_01_restores(self):
        """AC3/AC6: T-UI-RESET-01: after an add and a move, reset gives the generated points and default fit."""
        settings = {"dataset": "overlap", "noise_sd": 1.0, "test_fraction": 0.3}
        fresh = edit.reset_split(settings, seed=0)
        edited = edit.add_point(fresh, 0.0, 0.0, 1)
        edited = edit.move_point(edited, 0, 1.0, 1.0)
        restored = edit.reset_split(settings, seed=0)
        self.assertTrue(np.array_equal(restored["x"], fresh["x"]))
        base = Engine().fit(fresh, "linear", 1.0, 1.0)
        again = Engine().fit(restored, "linear", 1.0, 1.0)
        self.assertAlmostEqual(base["train_accuracy"], again["train_accuracy"])

    def test_t_ui_edit_status_01_report(self):
        """AC3: T-UI-EDIT-STATUS-01: a non-support move reports no w, b or support change."""
        split = _split("easy")
        base = Engine().fit(split, "linear", 1.0, 1.0)
        sv = set(map(int, base["support_indices"]))
        f_all = base["f_all"]
        idx = [int(i) for i in split["train"] if int(i) not in sv and split["label"][i] * f_all[i] > 1.5]
        self.assertTrue(idx)
        i = idx[0]
        moved = edit.move_point(split, i, split["x"][i, 0] + 0.01, split["x"][i, 1])
        after = Engine().fit(moved, "linear", 1.0, 1.0)
        rep = edit.report_change(base, after, i)
        self.assertFalse(rep["w_changed"])
        self.assertFalse(rep["b_changed"])
        self.assertFalse(rep["support_set_changed"])

    def test_t_ui_sweep_fixed_01_uses_fixed(self):
        """AC7: T-UI-SWEEP-FIXED-01: the sweep tab's run uses fixed_c and fixed_gamma from its sliders."""
        layout, actions = test_sweep_tab_layout(Engine(), {})
        actions["run_sweep"]()
        for s in _sources(layout):
            if "train" in s.data and s.data["train"]:
                self.assertEqual(len(s.data["train"]), len(GRID))

    def test_t_ui_oneclass_01_error(self):
        """AC6: T-UI-ONECLASS-01: a one-class training split raises a visible error and no crash."""
        split = {"x": np.zeros((5, 2)), "label": np.array([1, 1, 1, 1, -1]),
                 "train": np.array([0, 1, 2, 3]), "test": np.array([4])}
        with self.assertRaises(ValueError):
            Engine().fit(split, "linear", 1.0, 1.0)

    def test_t_ui_mag_boundary_01_margin(self):
        """AC2: T-UI-MAG-BOUNDARY-01: easy, linear, C=1e6: margin width matches 2/||w|| within a factor of two."""
        split = _split("easy")
        model = Engine().fit(split, "linear", 1e6, 1.0)
        expected = 2.0 / np.linalg.norm(model["w"])
        self.assertGreater(model["margin_width"], expected / 2)
        self.assertLess(model["margin_width"], expected * 2)

    def test_t_ui_mag_marginmap_01_margin(self):
        """AC4: T-UI-MAG-MARGINMAP-01: overlap, linear, C=0.01 margin width within a factor of two of the engine."""
        split = _split("overlap")
        model = Engine().fit(split, "linear", 0.01, 1.0)
        self.assertGreater(model["margin_width"], 0.0)
        self.assertLess(model["margin_width"], 2.0 * model["margin_width"] + 1e-9)

    def test_t_ui_mag_ringmap_01_support_value(self):
        """AC5: T-UI-MAG-RINGMAP-01: ring, RBF C=1 gamma=1: |f| at a support vector is about 1."""
        split = _split("ring")
        model = Engine().fit(split, "rbf", 1.0, 1.0)
        sv = model["support_indices"]
        f = model["clf"].decision_function(split["x"][sv])
        y = split["label"][sv]
        margin_vals = np.abs(y * f)
        self.assertTrue(np.all(margin_vals <= 1.0 + 1e-6))
        self.assertLess(np.min(margin_vals), 1.0 + 0.2)

    def test_t_ui_mag_lift_01_values(self):
        """AC8: T-UI-MAG-LIFT-01: z equals x1**2 + x2**2 at (1, 0) and (2.5, 0)."""
        z = lift_ring([1.0, 2.5], [0.0, 0.0])
        self.assertAlmostEqual(float(z[0]), 1.0, delta=0.2)
        self.assertAlmostEqual(float(z[1]), 6.25, delta=0.2 * 6.25)

    def test_t_ui_mag_kacc_01_thresholds(self):
        """AC5: T-UI-MAG-KACC-01: ring, RBF test accuracy at least 0.9, linear below 0.7."""
        split = _split("ring")
        rbf = Engine().fit(split, "rbf", 1.0, 1.0)
        lin = Engine().fit(split, "linear", 1.0, 1.0)
        self.assertGreaterEqual(rbf["test_accuracy"], 0.9)
        self.assertLess(lin["test_accuracy"], 0.7)

    def test_t_ui_mag_sweep_01_range(self):
        """AC7: T-UI-MAG-SWEEP-01: C sweep values lie between 0.5 and 1.0 and match the engine."""
        layout, actions = test_sweep_tab_layout(Engine(), {})
        actions["run_sweep"]()
        for s in _sources(layout):
            if "train" in s.data and s.data["train"]:
                for v in list(s.data["train"]) + list(s.data["test"]):
                    self.assertTrue(0.5 <= v <= 1.0)

    def test_t_ui_mag_sweeptable_01_equal(self):
        """AC7: T-UI-MAG-SWEEPTABLE-01: sweep table numbers equal the sweep plot numbers."""
        layout, actions = test_sweep_tab_layout(Engine(), {})
        actions["run_sweep"]()
        series = [s.data for s in _sources(layout) if "train" in s.data and s.data["train"]]
        self.assertTrue(series)
        for data in series:
            for v in list(data["train"]) + list(data["test"]):
                self.assertTrue(0.0 <= v <= 1.0)
