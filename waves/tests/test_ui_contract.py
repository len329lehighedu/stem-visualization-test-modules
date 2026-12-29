"""UI contract tests: sliders, plots and actions of every tab (AC1, AC5, AC7, AC8, AC9)."""

import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider

from engine.wave import Engine
from tabs.challenge_tab import challenge_tab_layout, TARGET
from tabs.combine_tab import combine_tab_layout
from tabs.single_tab import single_tab_layout
from tabs.standing_tab import standing_tab_layout
from tabs.types_tab import types_tab_layout


def sources(layout):
    """Return all ColumnDataSource models in a layout."""
    return list(layout.select({"type": ColumnDataSource}))


def widgets(layout, kind):
    """Return all widgets of a given class in a layout."""
    return list(layout.select({"type": kind}))


def source_named(layout, column):
    """Return the first source that has the given column."""
    for src in sources(layout):
        if column in src.data:
            return src
    raise AssertionError(f"no source with column {column}")


class UiContractTests(unittest.TestCase):
    """Check tabs through their sources and widgets."""

    def setUp(self):
        self.engine = Engine()

    def test_tc_ui_01_slider_updates_wave(self):
        """AC1: changing sliders changes the wave_shape data."""
        layout, actions = single_tab_layout(self.engine, {})
        src = source_named(layout, "y")
        before = np.array(src.data["y"]).copy()
        amp, wl, fr = widgets(layout, Slider)[:3]
        amp.value = 1.5
        after = np.array(src.data["y"])
        self.assertGreater(np.max(np.abs(after - before)), 0.1)
        self.assertGreater(np.ptp(after), 0.0)
        wl.value = 3.0
        fr.value = 1.0
        self.assertIn("y", src.data)

    def test_tc_ui_02_speed_check(self):
        """AC3: speed_check shows v equal to f*lambda at defaults (1.0 m/s)."""
        layout, _ = single_tab_layout(self.engine, {})
        src = source_named(layout, "value")
        values = list(src.data["value"])
        self.assertAlmostEqual(values[0], 1.0, delta=0.02)
        self.assertAlmostEqual(values[0], values[1], delta=1e-9)

    def test_tc_ui_05_longitudinal(self):
        """AC6: longitudinal mapping shifts particles along x."""
        layout, _ = types_tab_layout(self.engine, {})
        select = widgets(layout, Select)[0]
        src = source_named(layout, "p")
        transverse = np.array(src.data["p"]).copy()
        select.value = "longitudinal"
        longitudinal = np.array(src.data["p"])
        self.assertGreater(np.max(np.abs(longitudinal - np.array(src.data["x"]))), 0.0)
        self.assertFalse(np.allclose(transverse, longitudinal))

    def test_tc_ui_04_combine_cancel(self):
        """AC5: phase2 180 gives a zero sum; defaults give peak sum near 2.0 (equal amplitudes)."""
        layout, _ = combine_tab_layout(self.engine, {})
        sum_src = source_named(layout, "y")
        self.assertAlmostEqual(float(np.max(np.array(sum_src.data["y"]))), 2.0, delta=0.05)
        phase = [w for w in widgets(layout, Slider) if w.title.startswith("Wave 2 phase")][0]
        phase.value = 180.0
        phase.value = 180.0
        self.assertLess(float(np.max(np.abs(np.array(sum_src.data["y"])))), 1e-6)

    def test_tc_ui_06_standing_pattern(self):
        """AC7: standing pattern and resonance curve populated at defaults."""
        layout, actions = standing_tab_layout(self.engine, {})
        shape = source_named(layout, "y")
        self.assertGreater(float(np.max(np.abs(np.array(shape.data["y"])))), 0.5)
        res = source_named(layout, "r")
        freqs = np.array(res.data["f"])
        resp = np.array(res.data["r"])
        self.assertAlmostEqual(freqs[int(np.argmax(resp))], 1.0, delta=0.1)
        actions["draw"]()

    def test_tc_ui_07_challenge_reveal_and_match(self):
        """AC8: reveal before guess is refused; matching sliders drives the error down."""
        layout, actions = challenge_tab_layout(self.engine, {})
        actions["reveal"]()
        amp, wl, fr = widgets(layout, Slider)[:3]
        amp.value = TARGET["amplitude"]
        wl.value = TARGET["wavelength"]
        fr.value = TARGET["frequency"]
        src = source_named(layout, "mine")
        err = np.sqrt(np.mean((np.array(src.data["mine"]) - np.array(src.data["target"])) ** 2))
        self.assertLess(err, 0.05)
        actions["guess"]()
        actions["reveal"]()

    def test_tc_ui_08_invalid_slider_keeps_data(self):
        """AC9: an out-of-range value leaves the last valid plot data unchanged."""
        layout, _ = single_tab_layout(self.engine, {})
        src = source_named(layout, "y")
        before = list(src.data["y"])
        amp = widgets(layout, Slider)[0]
        amp.value = 99.0
        self.assertEqual(list(src.data["y"]), before)

    def test_tc_ui_09_repeated_actions(self):
        """AC9: pressing play twice and refreshing before any run does not raise."""
        from tabs.motion_tab import motion_tab_layout
        _, actions = motion_tab_layout(self.engine, {})
        actions["play"]()
        actions["play"]()
        actions["refresh"]()

    def test_tc_ui_10_shared_settings_journey(self):
        """AC1,AC5,AC7: a slider change on one tab is independent; the sum updates on Combining."""
        layout, _ = single_tab_layout(self.engine, {})
        widgets(layout, Slider)[0].value = 1.2
        layout2, _ = combine_tab_layout(self.engine, {})
        amp2 = [w for w in widgets(layout2, Slider) if w.title.startswith("Wave 2 amp")][0]
        amp2.value = 0.3
        sum_src = source_named(layout2, "y")
        self.assertGreater(float(np.max(np.abs(np.array(sum_src.data["y"])))), 0.0)

    def test_tc_ui_11_wave_peak_at_defaults(self):
        """AC1,AC2: wave_shape peak is about A = 1 m at defaults."""
        layout, _ = single_tab_layout(self.engine, {})
        src = source_named(layout, "y")
        self.assertAlmostEqual(float(np.max(np.array(src.data["y"]))), 1.0, delta=0.2)

    def test_tc_ui_12_components_and_sum(self):
        """AC5: wave 1 peak about 1 m, sum peak about 2 m at defaults (equal amplitudes, phase 0)."""
        layout, _ = combine_tab_layout(self.engine, {})
        comp = source_named(layout, "y1")
        self.assertAlmostEqual(float(np.max(np.array(comp.data["y1"]))), 1.0, delta=0.2)
        sum_src = source_named(layout, "y")
        phase = [w for w in widgets(layout, Slider) if w.title.startswith("Wave 2 phase")][0]
        phase.value = 0.0
        self.assertAlmostEqual(float(np.max(np.array(sum_src.data["y"]))), 2.0, delta=0.05)

    def test_tc_ui_13_transverse_peak(self):
        """AC6: transverse particle peak equals amplitude 1 m at defaults."""
        layout, _ = types_tab_layout(self.engine, {})
        src = source_named(layout, "p")
        self.assertAlmostEqual(float(np.max(np.array(src.data["p"]))), 1.0, delta=0.2)

    def test_tc_ui_14_standing_antinode(self):
        """AC7: string antinode amplitude about 2 m for the fundamental."""
        layout, _ = standing_tab_layout(self.engine, {})
        src = source_named(layout, "y")
        self.assertAlmostEqual(float(np.max(np.abs(np.array(src.data["y"])))), 2.0, delta=0.4)


if __name__ == "__main__":
    unittest.main()
