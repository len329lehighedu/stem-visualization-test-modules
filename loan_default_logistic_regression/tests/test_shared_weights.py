"""Shared-weights journey: Reset on the Probability tab reaches the Threshold tab."""
import unittest

from bokeh.models import Slider

from engine import Engine
from tabs.probability_tab import probability_tab_layout
from tabs.threshold_tab import threshold_tab_layout


def _slider(layout, title):
    return {s.title: s for s in layout.select({"type": Slider})}[title]


class TestSharedWeights(unittest.TestCase):
    def test_reset_on_probability_reaches_threshold_tab(self):
        """F8/shared: change a weight on Probability, then Reset; the Threshold tab shows the fitted weight again."""
        engine = Engine(42)
        storage = {}
        prob_layout, prob_actions = probability_tab_layout(engine, storage)
        thr_layout, thr_actions = threshold_tab_layout(engine, storage)
        fitted_income = engine.fitted["b1"]

        _slider(prob_layout, "Income weight (per SD)").value = -2.0
        self.assertEqual(_slider(thr_layout, "Income weight (per SD)").value, -2.0)

        prob_actions["reset"]()
        thr_actions["sync"]()
        self.assertAlmostEqual(_slider(thr_layout, "Income weight (per SD)").value, fitted_income, places=9)
        self.assertAlmostEqual(engine.current_weights(storage)["b1"], fitted_income, places=9)

    def test_threshold_slider_does_not_write_stale_values_back(self):
        """F8/shared: after Reset, moving a Threshold slider keeps the fitted values for the other weights."""
        engine = Engine(42)
        storage = {}
        prob_layout, prob_actions = probability_tab_layout(engine, storage)
        thr_layout, thr_actions = threshold_tab_layout(engine, storage)
        _slider(prob_layout, "Income weight (per SD)").value = -2.0
        prob_actions["reset"]()
        thr_actions["sync"]()
        _slider(thr_layout, "Decision threshold (refuse if p at or above this)").value = 0.4
        self.assertAlmostEqual(engine.current_weights(storage)["b1"], engine.fitted["b1"], places=9)


if __name__ == "__main__":
    unittest.main()
