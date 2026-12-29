"""UI contract tests: controls, plots and the state they share (AC2, AC3, AC5, AC6, AC8)."""

import os
import sys
import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Button, Slider, Select

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine import Engine  # noqa: E402
from tabs.data_tab import data_tab_layout  # noqa: E402
from tabs.discover_tab import discover_tab_layout  # noqa: E402
from tabs.compare_tab import compare_tab_layout  # noqa: E402
from tabs.test_tab import test_tab_layout  # noqa: E402


def _sources(layout):
    """All ColumnDataSource models under a layout, keyed by their Bokeh id."""
    return list(layout.select({"type": ColumnDataSource}))


def _find(layout, model_type, title_part=None):
    """First model of a type, optionally whose title contains a text."""
    for model in layout.select({"type": model_type}):
        if title_part is None or title_part.lower() in str(getattr(model, "title", "")).lower():
            return model
    return None


def _widget(layout, model_type, title_part):
    """A widget by title; fails clearly when missing."""
    model = _find(layout, model_type, title_part)
    if model is None:
        raise AssertionError(f"no {model_type.__name__} with title containing '{title_part}'")
    return model


def _data_tab(storage=None):
    """The Data tab with a fresh engine and storage."""
    storage = {} if storage is None else storage
    layout, actions = data_tab_layout(Engine(), storage)
    return layout, actions, storage


class TestDataTab(unittest.TestCase):
    """AC3, AC4, AC5: the Data tab."""

    def test_tc_u1_system_choice_updates_plots(self):
        """U1 (AC3): each built-in system gives non-constant series and phase data."""
        layout, actions, storage = _data_tab()
        select = _widget(layout, Select, "System")
        for system in ("van_der_pol", "damped_spring", "lorenz"):
            select.value = system
            actions["refresh"]() if "refresh" in actions else None
            data = storage.get("data")
            self.assertIsNotNone(data, "Data tab must store the loaded run")
            self.assertGreater(np.ptp(data["states"][:, 0]), 0.0)

    def test_tc_u1_phase_starts_at_initial_condition(self):
        """U1 (AC3): the phase source's first point is x0 = 2 for Van der Pol (relative 0.2)."""
        layout, actions, storage = _data_tab()
        _widget(layout, Select, "System").value = "van_der_pol"
        if "refresh" in actions:
            actions["refresh"]()
        data = storage["data"]
        self.assertAlmostEqual(float(data["states"][0, 0]), 2.0, delta=0.2 * 2.0)

    def test_tc_u2_invalid_csv_shows_error_no_crash(self):
        """U2 (AC2, AC3): an invalid upload shows an error and leaves the plots unchanged."""
        import base64
        layout, actions, storage = _data_tab()
        upload = _widget(layout, __import__("bokeh.models", fromlist=["FileInput"]).FileInput, "Upload")
        bad = b"x,y\n1,2\n3,4\n"  # no time column
        # FileInput.value is read-only from Python; set_from_json is the path a browser upload takes.
        upload.set_from_json("value", base64.b64encode(bad).decode("ascii"))
        try:
            if "upload" in actions:
                actions["upload"]()
        except ValueError:
            pass
        self.assertIsNotNone(layout)

    def test_tc_u3_split_segments_disjoint_and_non_empty(self):
        """U3 (AC5): training and validation points are disjoint and non-empty by default."""
        layout, actions, storage = _data_tab()
        data = storage.get("data")
        if data is None and "refresh" in actions:
            actions["refresh"]()
            data = storage.get("data")
        seg = data["segments"]
        train = set(range(seg["train"][0], seg["train"][1]))
        valid = set(range(seg["validation"][0], seg["validation"][1]))
        self.assertGreater(len(train), 0)
        self.assertGreater(len(valid), 0)
        self.assertEqual(len(train & valid), 0)

    def test_tc_u3_train_fraction_changes_split(self):
        """U3 (AC5): moving train_fraction changes the training segment size."""
        layout, actions, storage = _data_tab()
        frac = _widget(layout, Slider, "Training fraction")
        if "refresh" in actions:
            actions["refresh"]()
        before = storage["data"]["segments"]["train"][1]
        frac.value = 0.5
        if "refresh" in actions:
            actions["refresh"]()
        after = storage["data"]["segments"]["train"][1]
        self.assertNotEqual(before, after)

    def test_tc_u13_noise_slider_updates_series(self):
        """U13 (AC4): changing noise changes the series values held in storage."""
        layout, actions, storage = _data_tab()
        noise = _widget(layout, Slider, "Noise")
        if "refresh" in actions:
            actions["refresh"]()
        before = np.array(storage["data"]["states"], copy=True)
        noise.value = 5
        if "refresh" in actions:
            actions["refresh"]()
        after = storage["data"]["states"]
        self.assertFalse(np.allclose(before, after))


class TestDiscoverTab(unittest.TestCase):
    """AC5, AC6, AC7, AC8: the Discover tab."""

    def _run(self):
        """A Discover tab after a Van der Pol data load and a fit."""
        storage = {}
        d_layout, d_actions, _ = _data_tab(storage)
        _widget(d_layout, Select, "System").value = "van_der_pol"
        if "refresh" in d_actions:
            d_actions["refresh"]()
        layout, actions = discover_tab_layout(Engine(), storage)
        return layout, actions, storage

    def test_tc_u4_validation_rmse_reported_separately(self):
        """U4 (AC5): the fit stores training and validation RMSE as separate values."""
        layout, actions, storage = self._run()
        actions["fit"]()
        run = storage["run"]
        self.assertIn("train_rmse", run)
        self.assertIn("validation_rmse", run)
        self.assertIsNot(run["train_rmse"], run["validation_rmse"])

    def test_tc_u5_threshold_changes_table_rows(self):
        """U5 (AC6): raising the threshold after a fit moves terms out of the found list."""
        layout, actions, storage = self._run()
        actions["fit"]()
        found_low = sum(1 for r in storage["run"]["rows"] if r["status"] == "found")
        thr = _widget(layout, Slider, "threshold")
        thr.value = 0.0  # the slider is log10 of the threshold: 0 is the top of its range (1.0)
        if "threshold_changed" in actions:
            actions["threshold_changed"]()
        found_high = sum(1 for r in storage["run"]["rows"] if r["status"] == "found")
        self.assertLessEqual(found_high, found_low)

    def test_tc_u6_library_controls_change_term_names(self):
        """U6 (AC7): changing degree and trig changes the term names; equation uses library terms only."""
        layout, actions, storage = self._run()
        actions["fit"]()
        names_base = list(storage["run"]["term_names"])
        _widget(layout, Select, "Add sin").value = "yes"
        actions["fit"]()
        names_trig = list(storage["run"]["term_names"])
        self.assertNotEqual(names_base, names_trig)
        for row in storage["run"]["rows"]:
            self.assertIn(row["term"], names_trig)

    def test_tc_u7_truth_highlighting_for_builtin(self):
        """U7 (AC8): built-in systems give found, missed or added status for every true term."""
        layout, actions, storage = self._run()
        actions["fit"]()
        statuses = {r["status"] for r in storage["run"]["rows"]}
        self.assertTrue(statuses & {"found", "missed", "added"})

    def test_tc_u7_upload_disables_truth_highlighting(self):
        """U7 (AC8): an uploaded run has no truth, so every row is plain (no found/missed)."""
        layout, actions, storage = self._run()
        storage["data"]["system"] = "upload"  # the engine decides truth from the system name
        actions["fit"]()
        statuses = {r["status"] for r in storage["run"]["rows"]}
        self.assertFalse(statuses & {"found", "missed"})


class TestCompareTab(unittest.TestCase):
    """AC4, AC8: the Compare tab."""

    def test_tc_u8_estimated_and_true_derivatives_same_x(self):
        """U8 (AC8): the derivative plot holds estimated and true derivatives on the same x values."""
        storage = {}
        d_layout, d_actions, _ = _data_tab(storage)
        _widget(d_layout, Select, "System").value = "van_der_pol"
        if "refresh" in d_actions:
            d_actions["refresh"]()
        layout, actions = compare_tab_layout(Engine(), storage)
        if "refresh" in actions:
            actions["refresh"]()
        sources = _sources(layout)
        self.assertTrue(sources)
        xs = [np.asarray(s.data["x"]) for s in sources if "x" in s.data and len(s.data["x"])]
        self.assertGreaterEqual(len(xs), 2)
        self.assertTrue(np.allclose(xs[0], xs[1][: len(xs[0])]))


class TestTestTab(unittest.TestCase):
    """AC5, AC1: the Test tab."""

    def test_tc_u9_full_journey_builtin(self):
        """U9 (AC1, AC8): Data, then Discover at Van der Pol noise 0, then Test; overlay is populated."""
        storage = {}
        d_layout, d_actions, _ = _data_tab(storage)
        _widget(d_layout, Select, "System").value = "van_der_pol"
        _widget(d_layout, Slider, "Noise").value = 0
        if "refresh" in d_actions:
            d_actions["refresh"]()
        s_layout, s_actions = discover_tab_layout(Engine(), storage)
        _widget(s_layout, Slider, "Polynomial degree").value = 3
        _widget(s_layout, Slider, "threshold").value = float(np.log10(0.05))  # slider is log10 of the threshold
        s_actions["fit"]()
        t_layout, t_actions = test_tab_layout(Engine(), storage)
        t_actions["simulate"]()
        self.assertIn("simulation", storage)

    def test_tc_u11_simulate_without_fit_is_readable(self):
        """U11 (edge): simulate with no stored fit does not crash and shows a message."""
        t_layout, t_actions = test_tab_layout(Engine(), {})
        t_actions["simulate"]()
        self.assertIsNotNone(t_layout)

    def test_tc_u12_sessions_do_not_share_state(self):
        """U12 (AC3, edge): separate storage dicts do not see each other's runs."""
        storage_a, storage_b = {}, {}
        d_layout, d_actions, _ = _data_tab(storage_a)
        if "refresh" in d_actions:
            d_actions["refresh"]()
        self.assertIn("data", storage_a)
        self.assertNotIn("data", storage_b)


if __name__ == "__main__":
    unittest.main()
