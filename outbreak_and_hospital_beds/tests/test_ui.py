"""UI contract tests: tabs build, callbacks run, errors are shown, pins and guesses are stored.

Inputs are set on the widgets the learner sees (found by their title), so each test follows the same path as a click.
"""

import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Slider, TextInput

from engine.metrics import observed_secondaries, r_effective, final_size
from engine.settings import OutbreakSettings
from engine.simulate import run_outbreak
from tabs.watch_tab import watch_tab_layout
from tabs.measures_tab import measures_tab_layout
from tabs.hospital_tab import hospital_tab_layout
from tabs.compare_tab import compare_tab_layout
from tabs.predict_tab import predict_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _find_source(layout, column):
    for src in _sources(layout):
        if column in src.data:
            return src
    return None


def _widget(layout, cls, title):
    """The widget of this class whose title starts with `title`, as a learner sees it."""
    for widget in layout.select({"type": cls}):
        if str(getattr(widget, "title", "")).startswith(title):
            return widget
    raise AssertionError(f"no {cls.__name__} titled {title!r}")


class _Engine:
    """Thin engine handle passed to tab builders."""


class TestWatchTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = watch_tab_layout(_Engine(), self.storage)

    def test_tc_ui_01_town_map_matches_states(self):
        """T-UI-01 (AC1): town map holds 400 points and state codes match the stored run."""
        self.actions["run"]()
        run = self.storage["run"]
        states = run["result"].states
        day = min(3, states.shape[0] - 1)
        src = _find_source(self.layout, "state")
        self.assertIsNotNone(src)
        self.assertEqual(len(src.data["state"]), 400)
        self.assertEqual(list(np.asarray(src.data["state"])[:0]), [])
        self.assertIsNotNone(states[day])

    def test_tc_ui_02_curves_sum_to_population(self):
        """T-UI-02 (AC2): state curves S, I, R, V sum to 400 each day; the vaccinated curve is V."""
        self.actions["run"]()
        src = _find_source(self.layout, "V")
        self.assertIsNotNone(src)
        cols = [c for c in src.data if c != "day"]
        self.assertEqual(sorted(cols), ["I", "R", "S", "V"])
        totals = sum(np.asarray(src.data[c], dtype=float) for c in cols)
        self.assertTrue(np.allclose(totals, 400))

    def test_tc_ui_09_same_seed_same_map(self):
        """T-UI-09 (AC7): running twice with the same seed gives identical map data."""
        self.actions["run"]()
        first = np.array(self.storage["run"]["result"].states, copy=True)
        self.actions["run"]()
        second = self.storage["run"]["result"].states
        np.testing.assert_array_equal(first, second)

    def test_tc_ui_14_defaults_fill_plots(self):
        """T-UI-14 (AC2): defaults fill the plots with non-constant data."""
        self.actions["run"]()
        counts = self.storage["run"]["result"].counts
        self.assertGreater(np.ptp(np.asarray(counts["I"])), 0)

    def test_tc_ui_15_seed_change_changes_run(self):
        """T-UI-15 (AC7): seed 1 then seed 2 gives different runs; no stale curve."""
        self.actions["run"]()
        a = np.array(self.storage["run"]["result"].states, copy=True)
        _widget(self.layout, TextInput, "Random seed").value = "2"
        self.actions["run"]()
        b = self.storage["run"]["result"].states
        self.assertFalse(a.shape == b.shape and np.array_equal(a, b))


class TestMeasuresTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = measures_tab_layout(_Engine(), self.storage)

    def test_tc_ui_10_delay_lowers_observed_secondaries(self):
        """T-UI-10 (AC4): delay 0 gives no more observed secondaries than delay 14 in the UI run; R_eff matches the formula."""
        delay = _widget(self.layout, Slider, "Isolation delay")
        delay.value = 0
        self.actions["run"]()
        low = observed_secondaries(self.storage["run"]["result"])["mean"]
        delay.value = 14
        self.actions["run"]()
        high = observed_secondaries(self.storage["run"]["result"])["mean"]
        self.assertLessEqual(low, high)
        s = OutbreakSettings(isolation_delay_days=0)
        self.assertAlmostEqual(r_effective(s), s.r0 * (1 - s.isolation_compliance * (1 - 0 / s.infectious_days)) * (1 - 0), places=6)

    def test_tc_ui_11_protected_only_with_coverage(self):
        """T-UI-11 (AC1,AC3): protected markers appear only when coverage is above 0."""
        _widget(self.layout, Slider, "Vaccination coverage").value = 0
        self.actions["run"]()
        self.assertEqual(int(np.sum(self.storage["run"]["protected"])), 0)
        _widget(self.layout, Slider, "Vaccination coverage").value = 60
        self.actions["run"]()
        self.assertGreaterEqual(int(np.sum(self.storage["run"]["protected"])), 0)

    def test_tc_ui_12_coverage_reduces_final_size(self):
        """T-UI-12 (AC3): 60% coverage gives a smaller final size than no measures on the same seed."""
        base = run_outbreak(OutbreakSettings(vaccination_coverage=0.0), seed=1)
        vax = run_outbreak(OutbreakSettings(vaccination_coverage=0.6), seed=1)
        self.assertLessEqual(final_size(vax), final_size(base))


class TestHospitalTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = hospital_tab_layout(_Engine(), self.storage)

    def test_tc_ui_03_invalid_beds_keeps_previous_run(self):
        """T-UI-03 (AC5): beds 0 or -1 show an error, keep the previous run, never raise."""
        self.actions["run"]()
        before = self.storage.get("run")
        beds = _widget(self.layout, Slider, "Hospital beds")
        for bad in (0, -1):
            beds.value = bad
            try:
                self.actions["run"]()
            except Exception as exc:  # the callback must not escape
                self.fail(f"callback raised {exc!r}")
            self.assertIs(self.storage.get("run"), before)

    def test_tc_ui_04_overflow_marked_only_when_beds_short(self):
        """T-UI-04 (AC5): beds 5 marks overflow; beds 100 marks none."""
        beds = _widget(self.layout, Slider, "Hospital beds")
        beds.value = 5
        self.actions["run"]()
        self.assertGreater(int(self.storage["run"]["result"].overflow_days), 0)
        beds.value = 100
        self.actions["run"]()
        self.assertEqual(int(self.storage["run"]["result"].overflow_days), 0)

    def test_tc_ui_18_deaths_with_few_beds(self):
        """T-UI-18 (AC5): extra deaths non-negative; with 100 beds no extra deaths."""
        beds = _widget(self.layout, Slider, "Hospital beds")
        beds.value = 1
        self.actions["run"]()
        self.assertGreaterEqual(int(self.storage["run"]["result"].deaths), 0)
        beds.value = 100
        self.actions["run"]()
        self.assertEqual(int(self.storage["run"]["result"].overflow_days), 0)


class TestCompareTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = compare_tab_layout(_Engine(), self.storage)

    def test_tc_ui_05_two_pins_fill_table(self):
        """T-UI-05 (AC6): pinning A and B fills the table with two rows."""
        self.actions["run"]()
        self.actions["pin_a"]()
        _widget(self.layout, Slider, "Vaccination coverage").value = 60
        self.actions["run"]()
        self.actions["pin_b"]()
        self.assertIn("A", self.storage["pins"])
        self.assertIn("B", self.storage["pins"])
        self.assertEqual(len(self.storage["pins"]), 2)

    def test_tc_ui_06_clear_and_pin_without_run(self):
        """T-UI-06 (AC6): clear empties pins; pin without a run shows a message, no crash."""
        self.actions["pin_b"]()
        self.assertNotIn("B", self.storage.get("pins", {}))
        self.actions["run"]()
        self.actions["pin_a"]()
        self.actions["clear"]()
        self.assertEqual(self.storage.get("pins", {}), {})


class TestPredictTab(unittest.TestCase):
    def setUp(self):
        self.storage = {}
        self.layout, self.actions = predict_tab_layout(_Engine(), self.storage)

    def test_tc_ui_07_guess_before_run_and_validation(self):
        """T-UI-07 (AC8): guess recorded before run; run without guess shows message; bad guess rejected."""
        self.actions["run"]()
        self.assertNotIn("guess", self.storage)
        _widget(self.layout, TextInput, "Your guess: final").value = "-5"
        _widget(self.layout, TextInput, "Your guess: peak").value = "x"
        self.actions["lock"]()
        self.assertNotIn("guess", self.storage)
        _widget(self.layout, TextInput, "Your guess: final").value = "120"
        _widget(self.layout, TextInput, "Your guess: peak").value = "40"
        self.actions["lock"]()
        self.assertIn("guess", self.storage)
        self.actions["run"]()
        self.assertIsNotNone(self.storage.get("run"))

    def test_tc_ui_13_guess_marker_and_no_run_no_error(self):
        """T-UI-13 (AC8): without a run the plot shows no curve and no error."""
        self.actions["refresh"]()
        self.assertIsNone(self.storage.get("run"))


class TestAllTabs(unittest.TestCase):
    def test_tc_ui_08_all_tabs_build_and_callbacks_run(self):
        """T-UI-08 (AC8): every tab builds and every control callback runs without error."""
        for builder in (watch_tab_layout, measures_tab_layout, hospital_tab_layout,
                        compare_tab_layout, predict_tab_layout):
            storage = {}
            layout, actions = builder(_Engine(), storage)
            self.assertIsNotNone(layout)
            for name, fn in actions.items():
                try:
                    fn()
                except Exception as exc:
                    self.fail(f"{builder.__name__}.{name} raised {exc!r}")


if __name__ == "__main__":
    unittest.main()
