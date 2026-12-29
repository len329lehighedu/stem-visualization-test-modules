"""Student prompt: the held-out check is hidden until the student answers the prompt."""
import unittest

from bokeh.models import Button, Div

from engine.engine import Engine
from tabs.train_tab import train_tab_layout
from tabs.next_experiment_tab import next_experiment_tab_layout


def all_text(layout):
    return " ".join(str(m.text) for m in layout.select({"type": Div}))


class TestNextExperimentPrompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_prompt_gates_held_out_check(self):
        """Student answers the prompt on the Next experiment tab; the check appears only after."""
        storage = {}
        _, train_actions = train_tab_layout(self.engine, storage)
        train_actions["train"]()
        layout, actions = next_experiment_tab_layout(self.engine, storage)
        actions["refresh"]()
        self.assertIn("Answer the question above", all_text(layout))
        buttons = [b for b in layout.select({"type": Button})
                   if b.label == "Show the held-out check"]
        self.assertEqual(len(buttons), 1)
        actions["answer"]()
        self.assertIn("You answered", all_text(layout))
        self.assertNotIn("Answer the question above", all_text(layout))


if __name__ == "__main__":
    unittest.main()
