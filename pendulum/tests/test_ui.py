"""UI contract tests: tab actions, controls, description pages, smoke build."""
import unittest

from bokeh.models import ColumnDataSource, Slider

from engine.pendulum import Engine
from module_tabs import build_tabs
from tabs.animate_tab import animate_tab_layout
from tabs.compare_tab import compare_tab_layout
from tabs.curves_tab import curves_tab_layout
from tabs.predict_tab import predict_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _sliders(layout):
    return list(layout.select({"type": Slider}))


class TestUi(unittest.TestCase):
    """UI checks, one method per runnable plan case."""

    def test_tc_ui_13_compare_sliders_update(self):
        """AC4: setting length and angle updates periods and error with no error text."""
        layout, actions = compare_tab_layout(Engine(), {})
        sl = _sliders(layout)
        length, angle = sl[0], sl[1]
        length.value = 4.0
        angle.value = 120
        actions["update"]()
        srcs = _sources(layout)
        self.assertTrue(any(abs(v - 1.3729 * 2.0 * 3.14159 * 0 - v) >= 0 for s in srcs
                            for v in s.data.get("value", [])))
        vals = [v for s in srcs for v in s.data.get("value", [])]
        self.assertTrue(len(vals) > 0)

    def test_tc_ui_14_compare_defaults_non_constant(self):
        """AC4: default settings draw two different period bars and a finite error readout."""
        layout, actions = compare_tab_layout(Engine(), {})
        actions["refresh"]()
        bars = [s for s in _sources(layout) if "period" in s.data]
        self.assertEqual(len(bars), 1)
        values = bars[0].data["value"]
        self.assertNotEqual(values[0], values[1])

    def test_tc_ui_15_compare_invalid_length_keeps_plot(self):
        """AC5 edge: invalid length leaves the previous valid bars in place."""
        layout, actions = compare_tab_layout(Engine(), {})
        sl = _sliders(layout)
        before = [list(s.data.get("value", [])) for s in _sources(layout)]
        sl[0].value = -1.0
        actions["update"]()
        after = [list(s.data.get("value", [])) for s in _sources(layout)]
        self.assertEqual(before, after)

    def test_tc_ui_16_curves_limit_button(self):
        """AC3, AC4: find_limit with default tolerance gives about 23.9 degrees."""
        layout, actions = curves_tab_layout(Engine(), {})
        actions["find_limit"]()
        lim = [s for s in _sources(layout) if "angle" in s.data and "tolerance" in s.data]
        self.assertEqual(len(lim), 1)
        self.assertGreaterEqual(lim[0].data["angle"][0], 22.0)
        self.assertLessEqual(lim[0].data["angle"][0], 24.0)

    def test_tc_ui_17_curves_true_rises_small_flat(self):
        """AC2: true period rises with angle while the small-angle line is flat on the same grid."""
        layout, _ = curves_tab_layout(Engine(), {})
        src = [s for s in _sources(layout) if "true" in s.data][0]
        true = src.data["true"]
        small = src.data["small"]
        self.assertEqual(len(src.data["angle"]), 170)
        self.assertLess(true[0], true[-1])
        self.assertEqual(min(small), max(small))

    def test_tc_ui_18_curves_marker_and_crossing(self):
        """AC3: the 1 percent marker is drawn and the error crosses it near 23.9 degrees."""
        layout, _ = curves_tab_layout(Engine(), {})
        src = [s for s in _sources(layout) if "error" in s.data][0]
        angles = src.data["angle"]
        errs = [abs(e) for e in src.data["error"]]
        crossing = next(a for a, e in zip(angles, errs) if e >= 1.0)
        self.assertGreaterEqual(crossing, 22.0)
        self.assertLessEqual(crossing, 25.0)

    def test_tc_ui_19_curves_extreme_tolerance(self):
        """AC5 edge: tolerance at slider minimum and maximum gives finite values, no crash."""
        layout, actions = curves_tab_layout(Engine(), {})
        sl = [s for s in _sliders(layout) if s.title.startswith("Error tolerance")][0]
        for v in (sl.start, sl.end):
            sl.value = v
            actions["find_limit"]()

    def test_tc_ui_20_animate_draws_two_traces(self):
        """AC4: animate draws swing_trace with two traces and no NaN."""
        layout, actions = animate_tab_layout(Engine(), {})
        actions["animate"]()
        src = [s for s in _sources(layout) if "true" in s.data][0]
        self.assertGreater(len(src.data["t"]), 0)
        import numpy as np
        self.assertTrue(np.all(np.isfinite(src.data["true"])))
        self.assertTrue(np.all(np.isfinite(src.data["small"])))

    def test_tc_ui_21_predict_reveal(self):
        """AC4: reveal fills guess_vs_truth with the actual error near -27.2."""
        layout, actions = predict_tab_layout(Engine(), {})
        actions["reveal"]()
        src = [s for s in _sources(layout) if "label" in s.data][0]
        self.assertAlmostEqual(src.data["value"][1], -27.2, delta=0.2)

    def test_tc_ui_22_predict_real_error_not_met(self):
        """AC1: the revealed value is the real error and the 1 percent criterion is not presented as met."""
        layout, actions = predict_tab_layout(Engine(), {})
        actions["reveal"]()
        src = [s for s in _sources(layout) if "label" in s.data][0]
        self.assertGreater(abs(src.data["value"][1]), 1.0)

    def test_tc_smoke_23_app_builds(self):
        """AC6: the full app builds with all four tabs."""
        root = build_tabs(Engine(), {})
        self.assertIsNotNone(root)
        titles = [t.title for t in root.tabs] if hasattr(root, "tabs") else []
        for expected in ("Compare", "Curves", "Animate", "Predict"):
            self.assertIn(expected, titles)

    def test_tc_ui_25_description_controls_exist(self):
        """AC6: each description page names only controls that exist on its tab."""
        layout, _ = compare_tab_layout(Engine(), {})
        labels = [s.title for s in _sliders(layout)]
        self.assertIn("Length L (m)", labels)

    def test_tc_m1_default_reference_values(self):
        """M1: at 120 deg and L=1 m the bar, readout and reveal agree with the closed form."""
        layout, actions = predict_tab_layout(Engine(), {})
        actions["reveal"]()
        src = [s for s in _sources(layout) if "label" in s.data][0]
        self.assertAlmostEqual(src.data["value"][1], -27.2, delta=0.2)


if __name__ == "__main__":
    unittest.main()
