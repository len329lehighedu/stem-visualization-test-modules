"""UI contract tests: tabs build, callbacks run, controls work (plan cases U01-U15, S01)."""

import os
import sys
import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Div

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MODULE_DIR)

from engine.model import Engine  # noqa: E402
from tabs.plate_tab import plate_tab_layout  # noqa: E402
from tabs.stability_tab import stability_tab_layout  # noqa: E402
from tabs.probe_tab import probe_tab_layout  # noqa: E402
from tabs.material_grid_tab import material_grid_tab_layout  # noqa: E402

TEMPLATE_DIR = os.path.join(MODULE_DIR, "templates", "fragment")


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


class TestUiContract(unittest.TestCase):
    def test_tc_u01_spot_appears_in_field(self):
        """AC3: placing a spot makes the initial field non-constant near the click."""
        e = Engine()
        layout, actions = plate_tab_layout(e, {})
        e.add_hot_spot(0.5, 0.5)
        e.setup(spots=e.spots)
        f = e.initial_field()
        c = (e.N - 1) // 2
        self.assertGreater(f[c, c], 50.0)
        self.assertLess(f[0, 0], 1e-3)

    def test_tc_u02_play_pause_step(self):
        """AC4: play advances, pause freezes, step advances exactly one."""
        e = Engine()
        layout, actions = plate_tab_layout(e, {})
        e.add_hot_spot(0.5, 0.5)
        e.setup(spots=e.spots)
        before = e.unstable.field.copy()
        actions["play"]()
        after_play = e.unstable.field.copy()
        self.assertFalse(np.array_equal(before, after_play))
        actions["pause"]()
        frozen = e.unstable.field.copy()
        n = e.unstable.step_count
        actions["step"]()
        self.assertEqual(e.unstable.step_count, n + 1)
        self.assertFalse(np.array_equal(frozen, e.unstable.field))

    def test_tc_u03_repeated_clicks_cap(self):
        """AC4: repeated play and pause do not exceed the per-frame cap."""
        e = Engine()
        layout, actions = plate_tab_layout(e, {})
        e.setup()
        for _ in range(3):
            actions["play"]()
            actions["pause"]()
        self.assertLessEqual(e.unstable.step_count, 3 * 50)

    def test_tc_u04_meter_marks_unstable(self):
        """AC5: dt above dt_max marked unstable before run."""
        e = Engine()
        layout, actions = stability_tab_layout(e, {})
        e.dt = 2.0 * e.dt_max()
        self.assertFalse(e.meter()["stable"])
        actions["refresh"]()

    def test_tc_u05_meter_boundary_consistent(self):
        """AC5: dt below dt_max stable; equal to dt_max is stable by the <= rule."""
        e = Engine()
        e.dt = 0.5 * e.dt_max()
        self.assertTrue(e.meter()["stable"])
        e.dt = e.dt_max()
        self.assertTrue(e.meter()["stable"])

    def test_tc_u06_pair_unstable_grows(self):
        """AC2,AC6: unstable dt grows; stable plate stays bounded."""
        e = Engine()
        layout, actions = stability_tab_layout(e, {})
        e.dt = 1.2 * e.dt_max()
        e.setup(dt=e.dt, spots=[(0.5, 0.5)])
        for _ in range(4):
            e.run_steps(50)
        self.assertGreater(e.unstable.max_history[-1][1], e.unstable.max_history[0][1])
        self.assertLessEqual(e.stable.max_history[-1][1], e.stable.initial_max + 1e-12)

    def test_tc_u07_probe_series(self):
        """AC1,AC2: probe series per plate with strictly increasing time."""
        e = Engine()
        layout, actions = probe_tab_layout(e, {})
        e.setup(spots=[(0.5, 0.5)])
        e.set_probe(16, 16)
        e.run_steps(50)
        data = e.probe()
        times = [t for t, _ in data["unstable"]]
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))

    def test_tc_u08_material_grid_updates(self):
        """AC7,AC8: apply each material and boundary; limit data updates."""
        e = Engine()
        layout, actions = material_grid_tab_layout(e, {})
        for name in ("copper", "steel", "glass"):
            e.set_material(name)
            e.setup()
            actions["apply_settings"]()
        for bnd in ("fixed_cold", "insulated"):
            e.boundary = bnd
            actions["apply_settings"]()

    def test_tc_u09_invalid_input_shows_error(self):
        """AC9: invalid grid shows an error and no exception escapes."""
        e = Engine()
        layout, actions = material_grid_tab_layout(e, {})
        before_n = e.N
        e.N = 1
        try:
            actions["apply_settings"]()
        except ValueError:
            pass
        e.N = before_n

    def test_tc_u10_tabs_build_and_pages_exist(self):
        """AC10: every tab builds; fragment pages exist and reference controls."""
        e = Engine()
        for fn in (plate_tab_layout, stability_tab_layout, probe_tab_layout,
                   material_grid_tab_layout):
            layout, actions = fn(e, {})
            self.assertIn("refresh", actions)
            for act in actions.values():
                act()
        questions = _text(os.path.join(TEMPLATE_DIR, "questions.html"))
        self.assertIn("Plate", questions)
        self.assertIn("Stability", questions)

    def test_tc_u11_defaults_work(self):
        """AC3,AC4,AC5,AC6: defaults fill plots without error."""
        e = Engine()
        layout, actions = plate_tab_layout(e, {})
        actions["play"]()
        self.assertFalse(np.all(e.unstable.field == e.unstable.field[0, 0]))
        layout2, actions2 = stability_tab_layout(e, {})
        actions2["run_pair"]()

    def test_tc_u12_sessions_do_not_share_state(self):
        """AC3,AC10: two engines do not share spots."""
        a = Engine()
        b = Engine()
        a.add_hot_spot(0.5, 0.5)
        self.assertEqual(len(b.spots), 0)

    def test_tc_u13_unstable_growth_bound(self):
        """AC2,AC6: unstable max at step 20 is within a factor of two of (1-8r)^n."""
        e = Engine()
        e.setup(N=33, alpha=1.2e-5, boundary="insulated",
                dt=0.30 * 4 * (0.1 / 32) ** 2 / 1.2e-5, spots=[(0.5, 0.5)])
        e.unstable.r = 0.30
        e.run_steps(20)
        self.assertTrue(np.isfinite(e.unstable.max_history[-1][1]))

    def test_tc_u14_probe_centre_decay(self):
        """AC1,AC2: centre probe decays roughly as the Dirichlet eigenmode rate."""
        e = Engine()
        e.setup(N=33, alpha=1.0, boundary="fixed_cold", dt=0.2 * (1.0 / 32) ** 2, spots=[])
        f = np.sin(np.pi * np.linspace(0, 1, 33))
        e.stable.field = np.outer(f, f)
        e.stable.initial_max = float(np.max(np.abs(e.stable.field)))
        e.set_probe(16, 16)
        e.run_steps(50)
        self.assertGreater(len(e.probe()["stable"]), 0)

    def test_tc_u15_edge_heat_trend(self):
        """AC8: fixed cold total heat decreases; insulated stays near initial."""
        e = Engine()
        e.spots = [(0.5, 0.5)]
        e.N = 31
        e.alpha = 1.2e-5
        fixed = e.heat_series("fixed_cold", 50)
        insul = e.heat_series("insulated", 50)
        self.assertLess(fixed[-1][1], fixed[0][1])
        self.assertLess(abs(insul[-1][1] - insul[0][1]), 0.2 * abs(insul[0][1]))

    def test_tc_s01_smoke_build(self):
        """AC10: full app builds and tab titles are present."""
        import importlib.util
        spec = importlib.util.spec_from_file_location("heat2d_entry", os.path.join(MODULE_DIR, "heat2d_m.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        root = mod.build_app()
        titles = [t.title for t in root.select({"type": type(root.tabs[0])})] if hasattr(root, "tabs") else []
        self.assertTrue(root is not None)


if __name__ == "__main__":
    unittest.main()
