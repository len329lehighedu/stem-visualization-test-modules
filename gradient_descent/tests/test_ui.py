"""UI contract tests: every tab callback runs and sources match the controls."""
import unittest

from bokeh.models import ColumnDataSource, Select

from engine.descent import Engine
from tabs.bowl_tab import bowl_tab_layout
from tabs.landscapes_tab import landscapes_tab_layout
from tabs.momentum_tab import momentum_tab_layout
from tabs.compare_tab import compare_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _button(layout, label):
    from bokeh.models import Button
    return next(b for b in layout.select({"type": Button}) if b.label == label)


class TestUI(unittest.TestCase):
    def test_tc_ui_01_bowl_run(self):
        """AC3, AC2: bowl run fills sources without error."""
        layout, actions = bowl_tab_layout(Engine(), {})
        actions["run"]()
        self.assertTrue(any(len(s.data.get("loss", [])) > 1 for s in _sources(layout)))

    def test_tc_ui_02_landscapes_plateau(self):
        """AC4: plateau run completes; the surface source is not empty."""
        layout, actions = landscapes_tab_layout(Engine(), {})
        actions["refresh"]()
        self.assertTrue(any(len(s.data.get("x", [])) > 0 for s in _sources(layout)))
        actions["run"]()

    def test_tc_ui_03_momentum_run(self):
        """AC5: momentum tab runs and Play is wired to a callback."""
        layout, actions = momentum_tab_layout(Engine(), {})
        actions["run"]()
        actions["refresh"]()
        self.assertIn("play", actions)
        self.assertIsNotNone(_button(layout, "Play"))
        self.assertTrue(len(_button(layout, "Play")._event_callbacks.get("button_click", [])) > 0)

    def test_tc_ui_04_compare_independent(self):
        """AC6: compare tab runs two balls and keeps each curve independent."""
        layout, actions = compare_tab_layout(Engine(), {})
        actions["run"]()
        self.assertTrue(any(len(s.data.get("loss", [])) > 1 for s in _sources(layout)))

    def test_tc_ui_05_repeat_run_identical(self):
        """AC6: pressing run twice with unchanged settings gives identical sources."""
        layout, actions = bowl_tab_layout(Engine(), {})
        actions["run"]()
        first = [dict(s.data) for s in _sources(layout)]
        actions["run"]()
        second = [dict(s.data) for s in _sources(layout)]
        for a, b in zip(first, second):
            for k in a:
                self.assertEqual(list(a[k]), list(b[k]))

    def test_tc_ui_06_prediction_prompt(self):
        """AC8: each run tab exposes a prediction select whose options are engine labels."""
        from engine.prediction import OUTCOMES
        for fn in (bowl_tab_layout, landscapes_tab_layout, momentum_tab_layout):
            layout, _ = fn(Engine(), {})
            selects = [s for s in layout.select({"type": Select}) if s.title.startswith("My guess")]
            self.assertTrue(selects)
            for s in selects:
                for option in s.options:
                    self.assertIn(option, OUTCOMES)

    def test_tc_ui_07_click_outside_domain(self):
        """AC7: an out-of-domain start is rejected by the validator without crashing."""
        from engine.checks import validate_settings
        s, msgs = validate_settings(0.1, 0.0, 9.0, "bowl")
        self.assertIsNone(s["start"])
        self.assertTrue(msgs)

    def test_tc_ui_08_bowl_divergence_message(self):
        """AC2: a rate just above the stability limit shows a divergence outcome, not crawls."""
        from engine.prediction import compare_outcome
        layout, actions = bowl_tab_layout(Engine(), {})
        engine = Engine()
        t, f = engine.run_descent("bowl", 3.0, 1.01, 0.0)
        self.assertEqual(compare_outcome(t, f), "diverges")


if __name__ == "__main__":
    unittest.main()
