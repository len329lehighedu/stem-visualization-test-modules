"""UI test: after answering the prompt, the tab shows the real yields of held-out runs beside the proposals."""
import unittest

from bokeh.models import ColumnDataSource, DataTable

from engine.engine import Engine
from tabs.train_tab import train_tab_layout
from tabs.next_experiment_tab import next_experiment_tab_layout


def all_text(layout):
    parts = []
    for model in layout.select({"type": object}):
        text = getattr(model, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


class TestHeldOutUI(unittest.TestCase):
    def test_t_held_out_table_filled_after_prompt(self):
        """AC6: pressing the prompt fills the held-out table with five real yields."""
        storage = {}
        engine = Engine()
        _, train_actions = train_tab_layout(engine, storage)
        train_actions["train"]()
        # The held-out check needs the random split: the chosen catalyst has train and test rows there.
        storage["run"] = storage["comparison"]["random"]
        layout, actions = next_experiment_tab_layout(engine, storage)
        actions["answer"]()
        tables = [m for m in layout.select({"type": DataTable})]
        held = [t for t in tables if "real_yield" in [c.field for c in t.columns]]
        self.assertTrue(held)
        src = held[0].source
        self.assertEqual(len(src.data["real_yield"]), 5)
        self.assertTrue(all(isinstance(v, float) for v in src.data["real_yield"]))

    def test_t_held_out_message_under_split_by_catalyst(self):
        """AC6,AC7: under split by catalyst the check shows a visible message naming the split and no rows."""
        storage = {}
        engine = Engine()
        _, train_actions = train_tab_layout(engine, storage)
        train_actions["train"]()
        storage["run"] = storage["comparison"]["by_catalyst"]
        layout, actions = next_experiment_tab_layout(engine, storage)
        actions["answer"]()
        self.assertIn("random split", all_text(layout))
        tables = [m for m in layout.select({"type": DataTable})]
        held = [t for t in tables if "real_yield" in [c.field for c in t.columns]]
        self.assertEqual(len(held[0].source.data["real_yield"]), 0)


if __name__ == "__main__":
    unittest.main()
