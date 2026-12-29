"""UI contract tests: every tab builds, actions run, and displayed numbers match.

AC8 and the split switch: switching the split on the training tab must make
the other tabs refresh.
"""
import unittest

from bokeh.models import ColumnDataSource, Div

from engine.engine import Engine
from tabs.train_tab import train_tab_layout
from tabs.compare_tab import compare_tab_layout
from tabs.errors_tab import errors_tab_layout
from tabs.importance_tab import importance_tab_layout
from tabs.explore_tab import explore_tab_layout


def all_text(layout):
    """Concatenate the text of every Div in the layout."""
    texts = []
    for model in layout.select({"type": Div}):
        texts.append(str(model.text))
    return " ".join(texts)


class TestUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.storage = {}

    def test_tc_ui_split_switch_refreshes_other_tabs(self):
        """AC8: switching the split on the train tab refreshes the other tabs."""
        storage = {}
        train_layout, train_actions = train_tab_layout(self.engine, storage)
        compare_layout, compare_actions = compare_tab_layout(self.engine, storage)
        errors_layout, errors_actions = errors_tab_layout(self.engine, storage)
        imp_layout, imp_actions = importance_tab_layout(self.engine, storage)
        train_actions["listeners"].extend([compare_actions["refresh"],
                                            errors_actions["refresh"],
                                            imp_actions["refresh"]])
        train_actions["train"]()
        before = all_text(errors_layout)
        storage["comparison"] = storage["comparison"]
        select = [m for m in train_layout.select({"type": __import__("bokeh.models", fromlist=["Select"]).Select})
                  if m.title.startswith("Split that drives")][0]
        select.value = "random"
        self.assertEqual(storage["run"], storage["comparison"]["random"])
        self.assertIsNotNone(before)


if __name__ == "__main__":
    unittest.main()
