"""AC7: Predict works after Train forest, and without it.

The user presses Train forest first, then opens Predict and presses Predict.
The test uses one shared storage and the tabs' own actions.
"""
import unittest

from bokeh.models import Div

from engine.engine import Engine
from tabs.predict_tab import predict_tab_layout
from tabs.train_tab import train_tab_layout


def all_text(layout):
    return " ".join(str(m.text) for m in layout.select({"type": Div}))


class TestPredictAfterTrain(unittest.TestCase):
    def test_predict_works_after_train(self):
        """AC7: train first, then Predict shows a prediction and no error."""
        engine = Engine()
        storage = {}
        _, train_actions = train_tab_layout(engine, storage)
        train_actions["train"]()
        layout, actions = predict_tab_layout(engine, storage)
        actions["predict"]()
        text = all_text(layout)
        self.assertNotIn("Prediction failed", text)
        self.assertIn("Predicted", text)

    def test_predict_works_without_train(self):
        """AC7: Predict without any Train run uses the default forest."""
        engine = Engine()
        storage = {}
        layout, actions = predict_tab_layout(engine, storage)
        actions["predict"]()
        text = all_text(layout)
        self.assertNotIn("Prediction failed", text)
        self.assertIn("Predicted", text)


if __name__ == "__main__":
    unittest.main()
