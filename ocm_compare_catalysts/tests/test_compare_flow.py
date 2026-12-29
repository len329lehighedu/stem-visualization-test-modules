"""End-to-end flow test: the Compare button in the Explore tab draws two catalysts.

Builds the Explore tab the way the app does, picks two catalysts in the pickers,
presses Compare through the tab's own action and checks the shown result.
"""
import os
import sys
import unittest

from bokeh.models import ColumnDataSource, Div, Select

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app_paths import DATA_FILE  # noqa: E402
from engine.data_io import load_dataset  # noqa: E402
from tabs.explore_tab import explore_tab_layout  # noqa: E402


class TestCompareFlow(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.frame, _ = load_dataset(DATA_FILE)

    def test_compare_button_draws_two_catalysts(self):
        """AC1, AC2, AC3: pick two catalysts, press Compare, both appear with stats."""
        storage = {}
        layout, actions = explore_tab_layout(self.frame, storage)
        names = sorted(self.frame["Name"].unique())[:2]
        selects = {s.title: s for s in layout.select({"type": Select})}
        selects["Catalyst A"].value = names[0]
        selects["Catalyst B"].value = names[1]
        actions["compare"]()
        overlay = [s for s in layout.select({"type": ColumnDataSource})
                   if "series" in s.data]
        self.assertEqual(set(overlay[0].data["series"]), set(names))
        table = [s for s in layout.select({"type": ColumnDataSource})
                 if "catalyst_a" in s.data]
        self.assertEqual(table[0].data["measure"][0], "n experiments")
        expected_n = int((self.frame["Name"] == names[0]).sum())
        self.assertEqual(int(table[0].data["catalyst_a"][0]), expected_n)

    def test_compare_same_catalyst_shows_message(self):
        """AC5: picking the same catalyst shows a visible message in the tab."""
        storage = {}
        layout, actions = explore_tab_layout(self.frame, storage)
        name = sorted(self.frame["Name"].unique())[0]
        selects = {s.title: s for s in layout.select({"type": Select})}
        selects["Catalyst A"].value = name
        selects["Catalyst B"].value = name
        actions["compare"]()
        text = " ".join(d.text for d in layout.select({"type": Div}) if d.text)
        self.assertIn("different", text)


if __name__ == "__main__":
    unittest.main()
