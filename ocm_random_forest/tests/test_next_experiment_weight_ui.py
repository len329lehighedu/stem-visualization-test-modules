"""UI test: moving the explore weight after answering the prompt refreshes the held-out table."""
import unittest

from bokeh.models import DataTable, Slider

from engine.engine import Engine
from tabs.train_tab import train_tab_layout
from tabs.next_experiment_tab import next_experiment_tab_layout


class TestWeightRefreshesHeldOut(unittest.TestCase):
    def test_t_slider_refreshes_held_out_table(self):
        """AC4,AC6: after the prompt is answered, moving the slider updates the held-out table."""
        storage = {}
        engine = Engine()
        _, train_actions = train_tab_layout(engine, storage)
        train_actions["train"]()
        storage["run"] = storage["comparison"]["random"]
        layout, actions = next_experiment_tab_layout(engine, storage)
        actions["answer"]()
        held = [t for t in layout.select({"type": DataTable})
                if "real_yield" in [c.field for c in t.columns]][0]
        before = list(held.source.data["proposal_mu"])
        slider = [m for m in layout.select({"type": Slider}) if "Explore weight" in m.title][0]
        slider.value = 1.0
        after = list(held.source.data["proposal_mu"])
        self.assertEqual(len(after), 5)
        self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
