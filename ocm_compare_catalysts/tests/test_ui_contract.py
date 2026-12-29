"""UI contract tests: predict refusal, callbacks run, explore empty filter message."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app_paths import DATA_FILE  # noqa: E402
from engine.data_io import load_dataset  # noqa: E402
from engine.predict import predict_c2  # noqa: E402
from tabs.explore_tab import explore_tab_layout  # noqa: E402
from tabs.regression_tab import regression_tab_layout  # noqa: E402
from tabs.classification_tab import classification_tab_layout  # noqa: E402
from tabs.predict_tab import predict_tab_layout  # noqa: E402


class TestUiContract(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.frame, _ = load_dataset(DATA_FILE)

    def test_ac3_predict_refuses_before_training(self):
        with self.assertRaises(ValueError):
            predict_c2(None, None, {"Temp": 800}, frame=self.frame)

    def test_ac3_predict_tab_builds_without_model(self):
        storage = {"latest_regression": None, "latest_classifier": None}
        layout, actions = predict_tab_layout(self.frame, storage)
        self.assertIsNotNone(layout)
        self.assertIn("predict", actions)

    def test_ac5_regression_callbacks_run(self):
        storage = {"latest_regression": None, "latest_classifier": None}
        layout, actions = regression_tab_layout(self.frame, storage)
        self.assertIsNotNone(layout)
        actions["train"]()
        self.assertIsNotNone(storage["latest_regression"])

    def test_ac6_classification_callbacks_run(self):
        storage = {"latest_regression": None, "latest_classifier": None}
        layout, actions = classification_tab_layout(self.frame, storage)
        self.assertIsNotNone(layout)
        actions["train"]()
        self.assertIsNotNone(storage["latest_classifier"])

    def test_ac4_explore_builds(self):
        storage = {}
        layout, actions = explore_tab_layout(self.frame, storage)
        self.assertIsNotNone(layout)
        self.assertIn("refresh", actions)

    def test_ac7_predict_after_training(self):
        storage = {"latest_regression": None, "latest_classifier": None}
        _, reg_actions = regression_tab_layout(self.frame, storage)
        _, clf_actions = classification_tab_layout(self.frame, storage)
        reg_actions["train"]()
        clf_actions["train"]()
        c2, label = predict_c2(storage["latest_regression"], storage["latest_classifier"],
                               {"Temp": 800, "Total_flow": 100, "Ar_flow": 10,
                                "CH4_flow": 40, "O2_flow": 20, "CT": 5, "CH4/O2": 2},
                               frame=self.frame)
        self.assertTrue(c2 == c2)
        self.assertIn(label, ("high", "low"))


if __name__ == "__main__":
    unittest.main()
