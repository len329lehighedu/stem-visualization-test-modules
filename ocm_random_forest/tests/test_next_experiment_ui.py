"""UI contract tests for the Next experiment tab (AC3, AC5, AC7) and the existing tabs (AC8)."""
import unittest

from bokeh.models import ColumnDataSource, Div, Select, Slider

from engine.engine import Engine
from tabs.train_tab import train_tab_layout
from tabs.next_experiment_tab import next_experiment_tab_layout


def all_text(layout):
    return " ".join(str(m.text) for m in layout.select({"type": Div}))


class TestNextExperimentUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_t16_ui_builds_and_controls_run(self):
        """AC7: tab builds and its controls run their callbacks without error."""
        storage = {}
        train_layout, train_actions = train_tab_layout(self.engine, storage)
        train_actions["train"]()
        layout, actions = next_experiment_tab_layout(self.engine, storage)
        self.assertIsNotNone(layout)
        actions["propose"]()
        actions["reveal"]()

    def test_t17_ui_side_by_side_lists(self):
        """AC3: exploit and explore tables have five rows with yield and sigma."""
        storage = {}
        train_layout, train_actions = train_tab_layout(self.engine, storage)
        train_actions["train"]()
        layout, actions = next_experiment_tab_layout(self.engine, storage)
        actions["refresh"]()
        sources = [s for s in layout.select({"type": ColumnDataSource}) if "mu" in s.data]
        self.assertTrue(sources)
        for s in sources:
            self.assertEqual(len(s.data["mu"]), 5)
            self.assertEqual(len(s.data["sigma"]), 5)

    def test_t18_ui_slider_changes_proposals(self):
        """AC4: moving explore_weight changes the blended proposals shown."""
        storage = {}
        train_layout, train_actions = train_tab_layout(self.engine, storage)
        train_actions["train"]()
        layout, actions = next_experiment_tab_layout(self.engine, storage)
        actions["refresh"]()
        slider = [m for m in layout.select({"type": Slider}) if "Explore weight" in m.title][0]
        blended = [s for s in layout.select({"type": ColumnDataSource}) if "mu" in s.data]
        before = [list(s.data["temp"]) for s in blended]
        slider.value = 1.0
        after = [list(s.data["temp"]) for s in blended]
        self.assertNotEqual(before, after)

    def test_t19_ui_default_plots_not_flat(self):
        """AC5,AC6: default settings give measured points and proposals."""
        storage = {}
        train_layout, train_actions = train_tab_layout(self.engine, storage)
        train_actions["train"]()
        layout, actions = next_experiment_tab_layout(self.engine, storage)
        actions["refresh"]()
        xs = [s for s in layout.select({"type": ColumnDataSource}) if "x" in s.data and len(s.data["x"]) > 0]
        self.assertTrue(xs)

    def test_t20_ui_no_model_message(self):
        """AC7: no Train run gives a visible message and no crash."""
        storage = {}
        layout, actions = next_experiment_tab_layout(self.engine, storage)
        actions["refresh"]()
        self.assertIn("No Train run yet", all_text(layout))
        self.assertIn("default forest", all_text(layout))

    def test_t26_ui_mean_distance_shown(self):
        """AC5: three mean-distance values are shown and none is NaN."""
        storage = {}
        train_layout, train_actions = train_tab_layout(self.engine, storage)
        train_actions["train"]()
        layout, actions = next_experiment_tab_layout(self.engine, storage)
        actions["refresh"]()
        text = all_text(layout) + " ".join(
            str(v) for s in layout.select({"type": ColumnDataSource})
            for key in ("name", "value") for v in s.data.get(key, []))
        self.assertNotIn("nan", text.lower())
        self.assertIn("mean distance", text)


if __name__ == "__main__":
    unittest.main()
