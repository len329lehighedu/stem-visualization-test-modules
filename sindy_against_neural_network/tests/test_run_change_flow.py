"""The Test and Predict tabs as a person uses them: fit several runs, go from one to another, press again."""
import unittest

import numpy as np
from bokeh.events import ButtonClick
from bokeh.models import Button, Div, Select, Slider, TextInput
from bokeh.plotting import figure
from scipy.integrate import solve_ivp

from engine import systems
from engine.model import Engine
from tabs.predict_tab import predict_tab_layout
from tabs.test_tab import test_tab_layout as build_test_tab


def _config(system, **over):
    cfg = dict(noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=3, use_fourier=False, threshold=0.1,
               ridge_alpha=1e-6, derivative_method="central", system=system, split_type="time", block_length=20)
    cfg.update(over)
    return cfg


def _built_in(system):
    t, clean, observed = systems.generate_trajectory(system, 0.0, 0)
    return dict(t=t, clean=clean, observed=observed, state_names=systems.SYSTEMS[system]["names"], source="built-in")


def _upload():
    """A damped Duffing oscillator, x' = v, v' = -x - 0.3 v - x^3, as a person would upload it."""
    t = np.linspace(0, 30, 1500)
    y = solve_ivp(lambda _, s: [s[1], -s[0] - 0.3 * s[1] - s[0] ** 3], (0, 30), [2.0, 0.0],
                  t_eval=t, rtol=1e-9, atol=1e-11).y.T
    return dict(t=t, observed=y, state_names=["x", "v"], source="upload")


class RunChange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.fitted = [cls.engine.fit(_built_in(s), _config(s)) for s in ("van_der_pol", "pendulum", "lorenz")]
        cls.fitted.append(cls.engine.fit(_upload(), _config("upload", threshold=0.05)))
        cls.fitted.append(cls.engine.fit(_upload(), _config("upload", threshold=0.05, split_type="random_block")))
        cls.van_der_pol, cls.pendulum, cls.lorenz, cls.upload, cls.blocks = [r["run_id"] for r in cls.fitted]

    def setUp(self):
        self.storage = {"runs": {r["run_id"]: r for r in self.fitted}, "order": [r["run_id"] for r in self.fitted]}

    def _open(self, build):
        self.tab, self.do = build(self.engine, self.storage)
        self.do["refresh"]()
        self.pick = self.tab.select_one({"type": Select})

    def _plot(self, start):
        return next(f for f in self.tab.select({"type": figure}) if f.title.text.startswith(start))

    def _curves(self, start):
        """The curves a person sees in a plot, by their name in the legend."""
        out = {}
        for item in self._plot(start).legend[0].items:
            line = item.renderers[0]
            values = np.asarray(line.data_source.data[line.glyph.y], dtype=float)
            if item.visible and line.visible and np.isfinite(values).any():
                out[item.label.value] = values
        return out

    def _text(self):
        return " ".join(d.text for d in self.tab.select({"type": Div}))

    def _press(self):
        """Press the tab's button as the browser does."""
        button = self.tab.select_one({"type": Button})
        button._trigger_event(ButtonClick(button))


class TestTestTab(RunChange):
    def setUp(self):
        super().setUp()
        self._open(build_test_tab)

    def _rmse(self):
        return self.tab.select_one({"type": TextInput}).value

    def _starts(self):
        """The sliders in the order they stand on the page; select() gives them in any order."""
        controls = self.tab.children[0].children[0]
        return [w for w in controls.children if isinstance(w, Slider) and w.visible]

    def test_every_run_replaces_the_last_one_without_a_press(self):
        for rid in (self.van_der_pol, self.pendulum, self.lorenz, self.upload, self.blocks, self.van_der_pol):
            self.pick.value = rid
            names = self.storage["runs"][rid]["state_names"]
            self.assertIn(rid, self._plot("Trajectories").title.text)
            ref = "data" if rid in (self.upload, self.blocks) else "truth"
            self.assertEqual(set(self._curves("Trajectories")), {"%s %s" % (n, k) for n in names for k in (ref, "run")})
            self.assertEqual([s.title for s in self._starts()], ["Initial " + n for n in names])
            for s in self._starts():
                self.assertTrue(s.start <= s.value <= s.end, s.title)

    def test_pressing_again_from_another_start_draws_again(self):
        self.pick.value = self.pendulum
        before = self._curves("Trajectories")["x1 run"]
        for start in (1.0, -1.5):
            self._starts()[0].value = start
            self._press()
            now = self._curves("Trajectories")["x1 run"]
            self.assertAlmostEqual(now[0], start)
            self.assertFalse(np.array_equal(now, before))
            before = now

    def test_an_upload_starts_where_its_held_out_data_starts(self):
        for rid in (self.upload, self.blocks):
            self.pick.value = rid
            curves = self._curves("Trajectories")
            self.assertAlmostEqual(curves["x run"][0], curves["x data"][0])
            self.assertLess(float(self._rmse()), 0.05)
        self._starts()[0].value += 0.3
        self._press()
        self.assertEqual(self._rmse(), "n/a")
        self.assertIn("two different trajectories", self._text())

    def test_a_run_that_diverges_leaves_no_old_curve(self):
        self.pick.value = self.van_der_pol
        bad = dict(self.storage["runs"][self.pendulum], coefficients=np.abs(self.fitted[1]["coefficients"]) + 1.0)
        self.storage["runs"][self.pendulum] = bad
        self.pick.value = self.pendulum
        self.assertEqual(self._curves("Trajectories"), {})
        self.assertIn(self.pendulum + " diverged", self._plot("Trajectories").title.text)
        self.assertEqual(self._rmse(), "n/a")
        self.pick.value = self.van_der_pol
        self.assertIn("x1 run", self._curves("Trajectories"))


class TestPredictTab(RunChange):
    def setUp(self):
        super().setUp()
        self._open(predict_tab_layout)
        self.box = self.tab.select_one({"type": TextInput})

    def _error(self):
        return np.asarray(self._plot("Absolute error").renderers[0].data_source.data["err"], dtype=float)

    def test_every_run_replaces_the_last_one_without_a_press(self):
        for rid in (self.van_der_pol, self.pendulum, self.lorenz, self.upload, self.blocks, self.van_der_pol):
            self.pick.value = rid
            names = self.storage["runs"][rid]["state_names"]
            self.assertIn(rid, self._plot("Forecast").title.text)
            self.assertEqual(len(self.box.value.split(",")), len(names))
            ref = "data" if rid in (self.upload, self.blocks) else "truth"
            self.assertEqual(set(self._curves("Forecast")),
                             {"%s %s" % (n, k) for n in names for k in (ref, "forecast")})
            self.assertGreater(self._error().size, 10)

    def test_forecasting_again_with_another_start_and_horizon(self):
        self.pick.value = self.pendulum
        horizon = self.tab.select_one({"type": Slider})
        for start, length in (("1.0, 0.0", 20.0), ("-1.0, 0.5", 5.0)):
            self.box.value, horizon.value = start, length
            self._press()
            self.assertAlmostEqual(self._curves("Forecast")["x1 forecast"][0], float(start.split(",")[0]))
            self.assertEqual(self._plot("Forecast").renderers[0].data_source.data["t"][-1], length)

    def test_a_start_that_does_not_fit_leaves_no_old_curve(self):
        for wrong in ("1.0", "1, 2, 3", "one, two", "nan, 1"):
            self.pick.value = self.van_der_pol
            self.box.value = wrong
            self._press()
            self.assertEqual(self._curves("Forecast"), {}, wrong)
            self.assertEqual(self._error().size, 0)
            self.assertIn("enter 2 comma-separated numbers (x1, x2)", self._text())
            self.pick.value = self.pendulum
            self.assertIn("x1 forecast", self._curves("Forecast"))

    def test_an_upload_from_an_unmeasured_start_has_no_reference(self):
        self.pick.value = self.upload
        self.assertLess(np.median(self._error()), 0.05)
        self.box.value = "1.5, 0"
        self._press()
        self.assertEqual(set(self._curves("Forecast")), {"x forecast", "v forecast"})
        self.assertEqual(self._error().size, 0)
        self.assertIn("nothing to compare with", self._text())


if __name__ == "__main__":
    unittest.main()
