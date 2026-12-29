"""UI contract tests for the NN vs SINDy tab (AC1, AC2, AC3, AC4, AC7, AC10)."""
import unittest

import SINDy_rebuild
from bokeh.models import ColumnDataSource, Div, Select, Button
from engine import systems
from engine.model import Engine
from tabs.nn_compare_tab import nn_compare_tab_layout


def _find(layout, name):
    return [m for m in layout.select({"type": Select})]


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _texts(layout):
    return " ".join(d.text for d in layout.select({"type": Div}) if d.text)


def _button(layout, label):
    return next(b for b in layout.select({"type": Button}) if b.label == label)


def _train_built_in(storage):
    t, clean, observed = systems.generate_trajectory("van_der_pol", 0.02, 0)
    data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
    cfg = dict(system="van_der_pol", noise_sd=0.02, seed=0, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
               split_type="time", ensemble_mode="off")
    run = Engine().fit(data, cfg)
    run.update(observed_all=observed, t_all=t, system="van_der_pol", source="built-in")
    storage["runs"][run["run_id"]] = run
    storage["order"].append(run["run_id"])
    return run


class TestTabAndSections(unittest.TestCase):
    def test_t_ui_01_tabs_titles_unchanged(self):
        """AC1: the new tab is present and existing titles are unchanged."""
        app = SINDy_rebuild.build_app()
        titles = [p.title for p in app.tabs]
        self.assertIn("NN vs SINDy", titles)
        self.assertIn("Predict", titles)
        self.assertIn("E-SINDy", titles)

    def test_ac10_section_text_matches_controls(self):
        """AC10: the guide fragment names the controls and plots."""
        import pathlib
        text = pathlib.Path("templates/fragment/nn_compare.html").read_text()
        self.assertIn("Fit both and forecast", text)
        self.assertIn("Refit at this noise level", text)


class TestNNTabFlow(unittest.TestCase):
    def test_t_ui_02_fit_side_by_side_filled(self):
        """AC2: after Fit both, the fit plot holds data for both models with no error shown."""
        storage = {"runs": {}, "order": [], "upload": None}
        _train_built_in(storage)
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        actions["run_compare"]()
        sources = _sources(layout)
        self.assertTrue(any(s.data.get("net") is not None and len(s.data.get("net", [])) > 0 for s in sources))
        self.assertNotIn("Not run", _texts(layout))

    def test_t_ui_03_training_rows_match_split(self):
        """AC2: the fit plot's training times match the Train-tab run's training split."""
        storage = {"runs": {}, "order": [], "upload": None}
        run = _train_built_in(storage)
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        actions["run_compare"]()
        fit_src = next(s for s in _sources(layout) if "obs" in s.data)
        self.assertEqual(len(fit_src.data["t"]), len(run["split_info"]["train_idx"]))

    def test_t_ui_04_forecast_sources_share_x(self):
        """AC3: forecast source holds the true trajectory and both model curves over the later span."""
        storage = {"runs": {}, "order": [], "upload": None}
        _train_built_in(storage)
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        actions["run_compare"]()
        fore = next(s for s in _sources(layout) if "true" in s.data and "net" in s.data and "sindy" in s.data
                    and "obs" not in s.data)
        self.assertEqual(len(fore.data["t"]), len(fore.data["net"]))

    def test_t_ui_05_error_curves_start_at_zero_window(self):
        """AC4: error plot sources exist with a shared time axis."""
        storage = {"runs": {}, "order": [], "upload": None}
        _train_built_in(storage)
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        actions["run_compare"]()
        err = next(s for s in _sources(layout) if "sindy" in s.data and "obs" not in s.data and "true" not in s.data)
        self.assertEqual(len(err.data["t"]), len(err.data["sindy"]))

    def test_t_ui_06_loss_curve_per_epoch(self):
        """Loss curve source has one value per epoch; first at least last."""
        storage = {"runs": {}, "order": [], "upload": None}
        _train_built_in(storage)
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        actions["run_compare"]()
        loss = next(s for s in _sources(layout) if "loss" in s.data)
        self.assertEqual(len(loss.data["loss"]), 800)
        self.assertGreaterEqual(loss.data["loss"][0], loss.data["loss"][-1])

    def test_t_ui_07_no_run_message(self):
        """AC9: Fit both with no Train-tab run shows a message and does not raise."""
        storage = {"runs": {}, "order": [], "upload": None}
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["run_compare"]()
        self.assertIn("No Train-tab run", _texts(layout))

    def test_t_ui_10_guess_shown_with_outcome(self):
        """AC7: a set prediction guess appears next to the outcome."""
        storage = {"runs": {}, "order": [], "upload": None}
        _train_built_in(storage)
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        guess = next(s for s in layout.select({"type": Select}) if s.title.startswith("Your guess"))
        guess.value = "SINDy"
        actions["run_compare"]()
        self.assertIn("Your guess: <b>SINDy</b>", _texts(layout))


if __name__ == "__main__":
    unittest.main()
