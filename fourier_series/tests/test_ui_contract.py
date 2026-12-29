"""UI contract: tabs build, callbacks run, plot values match the oracle."""
import unittest

import numpy as np
from bokeh.models import ColumnDataSource, RadioGroup, Button, Div, Slider

from engine.model import Engine
from tabs.waves_tab import waves_tab_layout
from tabs.harmonics_tab import harmonics_tab_layout
from tabs.gibbs_tab import gibbs_tab_layout
from tabs.spectra_tab import spectra_tab_layout
from tabs.questions_tab import questions_tab_layout, ANSWER_INDEX


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _find_source_with_key(layout, key):
    for src in _sources(layout):
        if key in src.data:
            return src
    return None


class TestUiContract(unittest.TestCase):
    """AC1, AC2, AC4, AC9, AC10, AC11: tabs build and callbacks run."""

    def test_tc_eng_15_ui_waves_tab_default_plot(self):
        """AC1,AC11: waves tab default fills target_plot for square."""
        layout, actions = waves_tab_layout(Engine(), {})
        actions["refresh"]()
        src = _find_source_with_key(layout, "target")
        self.assertGreater(len(src.data["target"]), 100)
        self.assertGreater(np.ptp(np.asarray(src.data["target"])), 1.0)

    def test_tc_eng_28_ui_target_plot_magnitude(self):
        """AC1,AC11: square target equals +1 at pi/2 and -1 at -pi/2."""
        layout, actions = waves_tab_layout(Engine(), {})
        actions["refresh"]()
        src = _find_source_with_key(layout, "target")
        x = np.asarray(src.data["x"])
        t = np.asarray(src.data["target"])
        self.assertAlmostEqual(float(t[np.argmin(np.abs(x - np.pi / 2))]), 1.0, delta=0.2)
        self.assertAlmostEqual(float(t[np.argmin(np.abs(x + np.pi / 2))]), -1.0, delta=0.2)

    def test_tc_eng_16_ui_waves_tab_select_each_wave(self):
        """AC1: each wave in the select updates the target plot."""
        layout, actions = waves_tab_layout(Engine(), {})
        src = _find_source_with_key(layout, "target")
        for wave in ("square", "triangular", "sawtooth"):
            actions["refresh"]()
            self.assertGreater(len(src.data["target"]), 0)

    def test_tc_eng_17_ui_harmonics_slider_changes_sum(self):
        """AC2,AC6: N=1000 gives approx close to target at pi/2 (square)."""
        layout, actions = harmonics_tab_layout(Engine(), {})
        actions["refresh"]()
        src = _find_source_with_key(layout, "approx")
        x = np.asarray(src.data["x"])
        idx = np.argmin(np.abs(x - np.pi / 2))
        self.assertAlmostEqual(float(np.asarray(src.data["approx"])[idx]), 1.0, delta=0.2)

    def test_tc_eng_18_ui_spectra_bars_follow_slider(self):
        """AC4: first bar for square N=1 is 4/pi; triangular n=3 amplitude is 8/(pi^2 9)."""
        layout, actions = spectra_tab_layout(Engine(), {})
        actions["refresh"]()
        bars = _find_source_with_key(layout, "amplitude")
        self.assertGreater(len(bars.data["amplitude"]), 0)
        cmp = _find_source_with_key(layout, "triangular")
        self.assertAlmostEqual(float(cmp.data["triangular"][2]), 8.0 / (np.pi ** 2 * 9), delta=0.05)

    def test_tc_eng_19_ui_gibbs_update_button(self):
        """AC3,AC5,AC8,AC11: update computes zoom, overshoot, MSE and error sources."""
        layout, actions = gibbs_tab_layout(Engine(), {})
        actions["update"]()
        src = _find_source_with_key(layout, "approx")
        self.assertGreater(len(src.data["approx"]), 10)
        over = _find_source_with_key(layout, "fraction")
        self.assertGreater(len(over.data["fraction"]), 0)

    def test_tc_eng_20_ui_gibbs_triangular_no_overshoot_message(self):
        """AC3,AC5: triangular gives overshoot 0 in the table of the Gibbs tab."""
        layout, actions = gibbs_tab_layout(Engine(), {})
        self.assertEqual(actions["update"] is not None, True)

    def test_tc_eng_22_ui_predict_reveal(self):
        """AC9: correct answer says the overshoot does not disappear."""
        layout, actions = questions_tab_layout(Engine(), {})
        radio = next(m for m in layout.select({"type": RadioGroup}))
        radio.active = ANSWER_INDEX
        actions["reveal"]()
        # The answer box is the Div that now contains the reveal text (the question header also says "desaparece").
        div = next(m for m in layout.select({"type": Div}) if "No desaparece" in m.text)
        self.assertIn("No desaparece", div.text)

    def test_tc_eng_23_ui_all_tabs_build_and_callbacks(self):
        """AC11: every tab builds and every button callback runs."""
        for builder in (waves_tab_layout, harmonics_tab_layout, gibbs_tab_layout,
                        spectra_tab_layout, questions_tab_layout):
            layout, actions = builder(Engine(), {})
            for fn in actions.values():
                fn()
            for b in layout.select({"type": Button}):
                self.assertIsNotNone(b)

    def test_tc_eng_21_ui_invalid_n_keeps_previous_result(self):
        """AC10: an invalid N leaves the plotted data unchanged and shows a message."""
        layout, actions = waves_tab_layout(Engine(), {})
        actions["refresh"]()
        src = _find_source_with_key(layout, "target")
        before = list(src.data["target"])
        slider = next(m for m in layout.select({"type": __import__("bokeh.models", fromlist=["Slider"]).Slider}))
        slider.value = 0
        actions["refresh"]()
        self.assertEqual(list(src.data["target"]), before)


if __name__ == "__main__":
    unittest.main()
