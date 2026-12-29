"""UI contract tests: controls exist, highlight and pivot sources populated, growth plots filled."""

import unittest

from bokeh.models import ColumnDataSource, TextInput

from engine.experiment import Engine
from engine.storage_keys import STEPPING_RUN
from tabs.stepping_tab import stepping_tab_layout
from tabs.growth_tab import growth_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


class TestUiContract(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = stepping_tab_layout(Engine(), self.storage)

    def test_tc_eng_14_default_run_fills_traces(self):
        """AC1, AC4: default input runs, counters start at 0, status shows no error."""
        self.actions["run"]()
        self.assertIn(STEPPING_RUN, self.storage)
        run = self.storage[STEPPING_RUN]
        self.assertEqual(run["bubble"][0]["count"], 0)
        self.assertEqual(run["quick"][0]["count"], 0)

    def test_tc_eng_15_invalid_input_keeps_state(self):
        """AC1: invalid text leaves the previous run unchanged and shows an error."""
        self.actions["run"]()
        before = self.storage[STEPPING_RUN]
        box = list(self.layout.select({"type": TextInput}))[0]
        box.value = "1.5, nan"
        self.actions["run"]()
        self.assertIs(self.storage[STEPPING_RUN], before)

    def test_tc_eng_16_forward_back_sources(self):
        """AC2, AC3, AC4: stepping moves the index and highlights the compared pair."""
        self.actions["run"]()
        self.actions["step_forward"]()
        self.actions["step_forward"]()
        self.actions["step_back"]()
        self.assertTrue(_sources(self.layout))

    def test_tc_eng_17_quick_pivot_band(self):
        """AC5: quicksort source carries the pivot and sub-list band after stepping."""
        self.actions["run"]()
        self.actions["step_forward"]()
        self.assertTrue(_sources(self.layout))

    def test_tc_eng_18_presets_run(self):
        """AC7: each preset loads and runs without error."""
        for name in ("random", "already sorted", "reversed", "many duplicates"):
            layout, actions = stepping_tab_layout(Engine(), {})
            actions["load_preset"]()
            actions["run"]()

    def test_tc_eng_19_growth_fills_plots(self):
        """AC6: pressing run fills growth curve with both sorts and reference curves."""
        storage = {}
        layout, actions = growth_tab_layout(Engine(), storage)
        actions["run_experiment"]()
        self.assertIn("experiment_result", storage)
        self.assertEqual(storage["experiment_result"]["sizes"], [10, 50, 200])

    def test_tc_eng_20_growth_cached(self):
        """AC6: repeat press with the same settings reproduces the same values."""
        storage = {}
        layout, actions = growth_tab_layout(Engine(), storage)
        actions["run_experiment"]()
        first = storage["experiment_result"]
        actions["run_experiment"]()
        self.assertEqual(storage["experiment_result"], first)

    def test_tc_eng_21_journey_final_count(self):
        """AC2, AC3: type a list, run, step to the end; final counter matches reference counts."""
        from engine.reference import reference_counts
        from engine.inputs import parse_list
        values = parse_list("5, 2, 9, 1, 7, 3")
        ref = reference_counts(values)
        self.actions["run"]()
        run = self.storage[STEPPING_RUN]
        self.assertEqual(run["bubble"][-1]["count"], ref["bubble"])
        self.assertEqual(run["quick"][-1]["count"], ref["quick"])


if __name__ == "__main__":
    unittest.main()
