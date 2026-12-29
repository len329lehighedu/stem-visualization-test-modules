"""Test-plan cases for the NN vs SINDy tab: T-UI-08..14 and T-SM-01 (AC1, AC2, AC3, AC4, AC6, AC9, AC10)."""
import base64
import builtins
import importlib
import sys
import unittest

import numpy as np
from bokeh.models import Button, ColumnDataSource, Div, FileInput, Select, Slider, TextInput

import SINDy_rebuild
from engine import systems
from engine.model import Engine
from tabs.nn_compare_tab import nn_compare_tab_layout
from tabs.train_tab import train_tab_layout


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _texts(layout):
    return " ".join(d.text for d in layout.select({"type": Div}) if d.text)


def _slider(layout, start):
    return next(w for w in layout.select({"type": Slider}) if w.title.startswith(start))


def _select(layout, start):
    return next(w for w in layout.select({"type": Select}) if w.title.startswith(start))


def _text(layout, start):
    return next(w for w in layout.select({"type": TextInput}) if w.title.startswith(start))


def _button(layout, label):
    return next(b for b in layout.select({"type": Button}) if b.label == label)


def _van_der_pol_storage(noise=0.0):
    """Storage holding one noise-free (or noisy) built-in Van der Pol run fitted on the Train-tab path."""
    t, clean, observed = systems.generate_trajectory("van_der_pol", noise, 0)
    data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
    cfg = dict(system="van_der_pol", noise_sd=noise, seed=0, train_fraction=0.7, poly_degree=3,
               use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
               split_type="time", block_length=20, ensemble_mode="off")
    run = Engine().fit(data, cfg)
    run.update(observed_all=observed, t_all=t, system="van_der_pol", source="built-in", clean=clean,
               derivative_method="central", dt=float(t[1] - t[0]))
    storage = {"runs": {run["run_id"]: run}, "order": [run["run_id"]], "upload": None}
    return storage, run


class TestT_UI_08_BudgetMessage(unittest.TestCase):
    def test_t_ui_08_out_of_budget_shows_message_and_keeps_plots(self):
        """AC9: out-of-budget width or epochs shows a status message and leaves previous plots unchanged."""
        storage, _ = _van_der_pol_storage()
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        actions["run_compare"]()
        before = [dict(s.data) for s in _sources(layout)]
        _slider(layout, "Network width").value = 128
        _slider(layout, "Training length").value = 3000
        actions["run_compare"]()
        self.assertIn("budget", _texts(layout).lower())
        after = [dict(s.data) for s in _sources(layout)]
        self.assertEqual(len(before), len(after))
        for b, a in zip(before, after):
            self.assertEqual(set(b), set(a))
            for key in b:
                self.assertTrue(np.array_equal(np.asarray(b[key], dtype=object),
                                               np.asarray(a[key], dtype=object)), key)


class TestT_UI_09_NoiseRefit(unittest.TestCase):
    def test_t_ui_09_noise_refit_reports_noise_and_disables_for_uploads(self):
        """AC6: refit at a chosen noise shows that noise in the change line; noise is disabled for uploads."""
        storage, _ = _van_der_pol_storage()
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        actions["run_compare"]()
        noise = _slider(layout, "Measurement noise")
        noise.value = 0.05
        actions["refit_noise"]()
        self.assertIn("change against the previous result", _texts(layout).lower())
        self.assertFalse(noise.disabled)
        upload_storage = {"runs": {}, "order": [], "upload": None}
        _, upload_actions = train_tab_layout(Engine(), upload_storage)
        train_layout, _ = train_tab_layout(Engine(), upload_storage)
        _select(train_layout, "System").value = "upload"
        upload_run = dict(next(iter(storage["runs"].values())), source="upload")
        upload_storage["runs"]["upl"] = upload_run
        upload_storage["order"].append("upl")
        layout_u, actions_u = nn_compare_tab_layout(Engine(), upload_storage)
        actions_u["refresh"]()
        self.assertTrue(_slider(layout_u, "Measurement noise").disabled)


class TestT_UI_11_BuiltInJourney(unittest.TestCase):
    def test_t_ui_11_train_then_compare_fills_all_four_plots(self):
        """AC2, AC3: train a built-in run, press run_compare, and assert on all four plots."""
        storage = {"runs": {}, "order": [], "upload": None}
        engine = Engine()
        _, train_actions = train_tab_layout(engine, storage)
        train_actions["fit"]()
        layout, actions = nn_compare_tab_layout(engine, storage)
        actions["refresh"]()
        actions["run_compare"]()
        srcs = _sources(layout)
        fit = next(s for s in srcs if "obs" in s.data and "net" in s.data)
        fore = next(s for s in srcs if "true" in s.data and "net" in s.data and "obs" not in s.data)
        err = next(s for s in srcs if "sindy" in s.data and "obs" not in s.data and "true" not in s.data)
        loss = next(s for s in srcs if "loss" in s.data)
        self.assertGreater(len(fit.data["t"]), 0)
        self.assertGreater(len(fore.data["t"]), 0)
        self.assertEqual(len(err.data["t"]), len(err.data["sindy"]))
        self.assertTrue(np.all(np.isfinite(loss.data["loss"])))


class TestT_UI_12_UploadJourney(unittest.TestCase):
    def test_t_ui_12_upload_run_compares_and_disables_noise(self):
        """AC2, AC3: an uploaded CSV run walks through the same comparison; noise_sd is disabled."""
        t = np.linspace(0, 20, 2000)
        y = np.column_stack([np.sin(t), np.cos(t)])
        # Full precision: %g keeps 6 digits, which rounds the times and fails the 1% spacing check.
        csv = "t,x1,x2\n" + "\n".join("%.10g,%.10g,%.10g" % (a, b, c) for a, (b, c) in zip(t, y)) + "\n"
        storage = {"runs": {}, "order": [], "upload": None}
        engine = Engine()
        train_layout, train_actions = train_tab_layout(engine, storage)
        _select(train_layout, "System").value = "upload"
        train_layout.select_one({"type": FileInput})._property_values["value"] = \
            base64.b64encode(csv.encode()).decode()
        train_actions["fit"]()
        self.assertEqual(len(storage["order"]), 1)
        layout, actions = nn_compare_tab_layout(engine, storage)
        actions["refresh"]()
        actions["run_compare"]()
        srcs = _sources(layout)
        self.assertTrue(any("net" in s.data and "obs" in s.data and len(s.data["t"]) > 0 for s in srcs))
        self.assertTrue(_slider(layout, "Measurement noise").disabled)


class TestT_UI_13_NonTimeSplitMessage(unittest.TestCase):
    def test_t_ui_13_random_split_shows_time_cut_message(self):
        """AC2: a Train-tab run with a non-time split shows that a time-based cut was used with the same fraction."""
        t, clean, observed = systems.generate_trajectory("van_der_pol", 0.0, 0)
        data = dict(t=t, observed=observed, clean=clean, state_names=["x1", "x2"], source="built-in")
        cfg = dict(system="van_der_pol", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=3,
                   use_fourier=False, threshold=0.1, ridge_alpha=1e-6, derivative_method="central",
                   split_type="random_sample", block_length=20, ensemble_mode="off")
        run = Engine().fit(data, cfg)
        run.update(observed_all=observed, t_all=t, system="van_der_pol", source="built-in", clean=clean,
                   derivative_method="central", dt=float(t[1] - t[0]))
        storage = {"runs": {run["run_id"]: run}, "order": [run["run_id"]], "upload": None}
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        actions["run_compare"]()
        self.assertIn("time-based", _texts(layout).lower())
        self.assertIn("same train fraction", _texts(layout).lower())


class TestT_SM_01_TorchMissing(unittest.TestCase):
    def test_t_sm_01_app_builds_when_torch_missing(self):
        """AC1: the full app builds with the new tab present when torch is missing; a message is shown, no crash."""
        real_import = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise ImportError("torch disabled for test")
            return real_import(name, *args, **kwargs)

        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "torch" or k.startswith("torch.")}
        builtins.__import__ = no_torch
        try:
            app = SINDy_rebuild.build_app()
            titles = [p.title for p in app.tabs]
            self.assertIn("NN vs SINDy", titles)
            engine = Engine()
            storage = {"runs": {}, "order": [], "upload": None}
            _, actions = nn_compare_tab_layout(engine, storage)
            actions["refresh"]()
            _, run = _van_der_pol_storage()
            storage["runs"][run["run_id"]] = run
            storage["order"].append(run["run_id"])
            layout, actions = nn_compare_tab_layout(engine, storage)
            actions["refresh"]()
            actions["run_compare"]()
            self.assertIn("PyTorch", _texts(layout))
        finally:
            builtins.__import__ = real_import
            sys.modules.update(saved)


class TestT_UI_14_VanDerPolMagnitudes(unittest.TestCase):
    def test_t_ui_14_noise_free_van_der_pol_plot_magnitudes(self):
        """AC2, AC3, AC4, AC10: noise-free Van der Pol with the default settings; pinned magnitudes."""
        storage, run = _van_der_pol_storage(noise=0.0)
        layout, actions = nn_compare_tab_layout(Engine(), storage)
        actions["refresh"]()
        _select(layout, "Train-tab run").value = run["run_id"]
        actions["run_compare"]()
        srcs = _sources(layout)
        fit = next(s for s in srcs if "obs" in s.data and "net" in s.data)
        fore = next(s for s in srcs if "true" in s.data and "net" in s.data and "obs" not in s.data)
        err = next(s for s in srcs if "sindy" in s.data and "obs" not in s.data and "true" not in s.data)
        loss = next(s for s in srcs if "loss" in s.data)
        # The built-in Van der Pol starts at (0.5, 0.5) (engine.systems); the first training point is that start.
        self.assertAlmostEqual(float(fit.data["obs"][0]), 0.5, delta=0.4)
        self.assertAlmostEqual(float(fit.data["sindy"][0]), 0.5, delta=0.4)
        # Forecast starts at t = 28.01 on the noise-free trajectory, where x1 is about 1.16.
        self.assertAlmostEqual(float(fore.data["true"][0]), 1.16, delta=0.4)
        self.assertAlmostEqual(float(err.data["sindy"][-1]), 1.0, delta=1.0)
        self.assertTrue(np.isfinite(loss.data["loss"][0]))
        self.assertGreater(loss.data["loss"][0], 0)
        self.assertLessEqual(1e-3, loss.data["loss"][0])
        self.assertLessEqual(loss.data["loss"][0], 1e3)
        self.assertIn("Result shown", _texts(layout))


if __name__ == "__main__":
    unittest.main()
