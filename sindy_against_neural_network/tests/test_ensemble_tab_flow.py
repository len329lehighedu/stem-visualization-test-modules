"""The E-SINDy tab as a person uses it: fit on the Train tab, open E-SINDy, set the controls, press Fit ensemble."""
import base64
import unittest

import numpy as np
from bokeh.models import Button, Div, FileInput, Select, Slider, Span, TextInput
from bokeh.plotting import figure
from scipy.integrate import solve_ivp

from engine.model import Engine
from tabs.ensemble_tab import ensemble_tab_layout
from tabs.train_tab import train_tab_layout

SPLITS = ("time", "random_sample", "random_block")


def _duffing_csv(noise=0.0):
    """A damped Duffing oscillator, x' = v, v' = -x - 0.3 v - x^3, as the bytes of a CSV file."""
    t = np.linspace(0, 30, 1500)
    y = solve_ivp(lambda _, s: [s[1], -s[0] - 0.3 * s[1] - s[0] ** 3], (0, 30), [2.0, 0.0],
                  t_eval=t, rtol=1e-9, atol=1e-11).y.T
    y = y + noise * np.random.default_rng(0).normal(size=y.shape)
    rows = ["t,x,v"] + ["%.10g,%.10g,%.10g" % (a, b, c) for a, (b, c) in zip(t, y)]
    return "\n".join(rows).encode()


class TestEnsembleTabFlow(unittest.TestCase):
    def setUp(self):
        self.storage = {"runs": {}, "order": []}
        self.engine = Engine()
        self.fits = []
        fit = self.engine.fit

        def recorded(data, config):
            run = fit(data, config)
            self.fits.append(run)
            return run
        self.engine.fit = recorded
        self.train, self.train_do = train_tab_layout(self.engine, self.storage)
        self.tab, self.tab_do = ensemble_tab_layout(self.engine, self.storage)

    def _upload(self, split="time", noise=0.0):
        """Choose the file and the split on the Train tab, press Fit, then open the E-SINDy tab."""
        self.train.select_one({"type": Select, "title": "System"}).value = "upload"
        self.train.select_one({"type": Select, "title": "Split type"}).value = split
        # The browser fills FileInput.value; from Python it is read-only.
        self.train.select_one({"type": FileInput})._property_values["value"] = (
            base64.b64encode(_duffing_csv(noise)).decode())
        self.train_do["fit"]()
        self.assertEqual(len(self.storage["order"]), 1, "the upload did not train")
        self.tab_do["refresh"]()

    def _press(self):
        self.tab_do["fit"]()
        text = " ".join(d.text for d in self.tab.select({"type": Div}))
        self.assertIn("Ensemble fitted", text)
        return self.fits[-1]

    def _control(self, kind, start):
        return next(w for w in self.tab.select({"type": kind}) if w.title.startswith(start))

    def _plot(self, start):
        return next(p for p in self.tab.select({"type": figure}) if p.title.text.startswith(start))

    def test_upload_reaches_the_ensemble_with_every_split(self):
        for split in SPLITS:
            with self.subTest(split=split):
                self.setUp()
                self._upload(split)
                run = self._press()
                base = self.storage["runs"][self.storage["order"][0]]
                self.assertEqual(run["split_type"], split)
                np.testing.assert_array_equal(run["split_info"]["train_idx"], base["split_info"]["train_idx"])
                names, coef = run["term_names"], run["ensemble"]["coefficients"]
                want = np.zeros_like(coef)
                want[names.index("v"), 0] = 1.0
                for term, value in (("x", -1.0), ("v", -0.3), ("x^3", -1.0)):
                    want[names.index(term), 1] = value
                np.testing.assert_allclose(coef, want, atol=0.06)

    def test_every_size_on_the_slider_can_be_fitted(self):
        self._upload()
        size = self._control(Slider, "Number of members")
        for value in (size.start, size.end):
            size.value = value
            self.assertEqual(self._press()["ensemble"]["n_size"], value)

    def test_the_seed_changes_the_resampling_and_not_the_split(self):
        self._upload("random_block", noise=0.01)
        first = self._press()
        self._control(TextInput, "Ensemble seed").value = "7"
        second = self._press()
        self.assertFalse(np.array_equal(first["ensemble"]["std_coef"], second["ensemble"]["std_coef"]))
        np.testing.assert_array_equal(first["split_info"]["train_idx"], second["split_info"]["train_idx"])

    def test_the_forecast_and_markers_follow_the_aggregation(self):
        self._upload(noise=0.01)
        drawn = {}
        for how in ("median", "mean"):
            self._control(Select, "Aggregation").value = how
            run = self._press()
            line = self._plot("Ensemble forecast").renderers[1].data_source.data["pred1"]
            np.testing.assert_array_equal(line, run["ensemble"]["val_pred"][:, 0])
            self.assertFalse(np.array_equal(line, run["val_pred"][:, 0]), "the single fit was drawn")
            spread = self._plot("How much")
            self.assertEqual(spread.legend.items[0].label.value, how)
            drawn[how] = line
        self.assertFalse(np.array_equal(drawn["median"], drawn["mean"]))

    def test_the_threshold_line_follows_the_slider(self):
        self._upload()
        self._control(Slider, "Inclusion threshold").value = 0.85
        self._press()
        line = next(r for r in self._plot("Which terms").center if isinstance(r, Span))
        self.assertAlmostEqual(line.location, 0.85)

    def test_the_button_is_wired(self):
        self.assertEqual([b.label for b in self.tab.select({"type": Button})], ["Fit ensemble"])


if __name__ == "__main__":
    unittest.main()
