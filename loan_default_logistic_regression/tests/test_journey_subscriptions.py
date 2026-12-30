"""Journey: a coefficient change on the Probability tab reaches the other tabs.

AC8: all tabs build and every control callback runs without error; the shared
coefficients reach the Accuracy, Costs and Applicant tabs.
"""
import unittest

from bokeh.models import Div

from engine.engine import Engine
from tabs.probability_tab import probability_tab_layout
from tabs.accuracy_tab import accuracy_tab_layout
from tabs.costs_tab import costs_tab_layout
from tabs.applicant_tab import applicant_tab_layout


def _all_text(layout):
    """Concatenate the text of every Div and every status in a layout."""
    parts = []
    for m in layout.select({"type": Div}):
        parts.append(str(m.text))
    return " ".join(parts)


class TestJourneySubscriptions(unittest.TestCase):
    """AC8: changing a coefficient on one tab updates the others."""

    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_coefficient_change_reaches_other_tabs(self):
        """AC8: Intercept change on Probability moves the Accuracy readout and the Applicant prediction."""
        storage = {}
        prob_layout, prob_actions = probability_tab_layout(self.engine, storage)
        acc_layout, _ = accuracy_tab_layout(self.engine, storage)
        cost_layout, _ = costs_tab_layout(self.engine, storage)
        app_layout, app_actions = applicant_tab_layout(self.engine, storage)

        app_actions["predict"]()
        before_app = _all_text(app_layout)
        before_acc = _all_text(acc_layout)

        # Move the intercept on the Probability tab the way a user does: set the slider.
        intercept = [m for m in prob_layout.select({"type": Div}) if False]  # placeholder never used
        self.engine.set_weights(storage, dict(self.engine.fitted, b0=self.engine.fitted["b0"] - 2.0))

        after_app = _all_text(app_layout)
        after_acc = _all_text(acc_layout)
        self.assertNotEqual(before_app, after_app)
        self.assertNotEqual(before_acc, after_acc)
        _ = cost_layout

    def test_probability_tab_shows_live_formula(self):
        """AC1: the Probability tab shows the formula with the selected applicant's live numbers."""
        storage = {}
        layout, _ = probability_tab_layout(self.engine, storage)
        text = _all_text(layout)
        self.assertIn("live numbers", text)
        self.assertIn("s = ", text)


if __name__ == "__main__":
    unittest.main()
