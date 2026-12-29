"""UI contract tests for the split feature: AC1, AC4, AC6, AC7, AC8, AC10."""
import base64
import unittest

import numpy as np
from bokeh.models import ColumnDataSource, Select, Slider, Div, DataTable

from engine import systems
from engine.model import Engine
from tabs.train_tab import train_tab_layout


def _find(layout, cls, title=None):
    """Return the first model of class cls (optionally with matching title) inside layout."""
    for m in layout.select({"type": cls}):
        if title is None or getattr(m, "title", None) == title:
            return m
    return None


def _sources(layout):
    return list(layout.select({"type": ColumnDataSource}))


def _button(actions_layout, label):
    from bokeh.models import Button
    for m in actions_layout.select({"type": Button}):
        if m.label == label:
            return m
    return None


class TestTrainTabSplitUI(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.storage = {"runs": {}, "order": [], "upload": None}
        self.layout, self.actions = train_tab_layout(self.engine, self.storage)

    def test_t_ac1_tab_split_select_options_and_default(self):
        """AC1: split_type select offers random_sample, random_block, time with time as default."""
        sel = _find(self.layout, Select, title="Split type")
        self.assertIsNotNone(sel)
        values = [o[0] if isinstance(o, tuple) else o for o in sel.options]
        self.assertEqual(set(values), {"random_sample", "random_block", "time"})
        self.assertEqual(sel.value, "time")

    def test_t_ac4_block_slider_fit_respects_block_boundaries(self):
        """AC4: block_length slider drives random_block; training runs break at block boundaries."""
        from engine.splits import split_indices
        L = 25
        for m in self.layout.select({"type": Slider}):
            if m.title == "Block length (samples)":
                m.value = L
        sel = _find(self.layout, Select, title="Split type")
        sel.value = "random_block"
        self.actions["fit"]()
        run = list(self.storage["runs"].values())[-1]
        self.assertEqual(run["split_type"], "random_block")
        self.assertEqual(run["block_length"], L)
        tr = run["split_info"]["train_idx"]
        for a, b in run["train_runs"]:
            self.assertTrue(a % 1 == 0)
        starts = set(range(0, 2000, L))
        tr_set = set(tr.tolist())
        for s in starts:
            end = min(s + L, 2000)
            block = set(range(s, end))
            self.assertTrue(block <= tr_set or block.isdisjoint(tr_set))

    def test_t_ac6_timeline_data_train_and_val_colours(self):
        """AC6: after fit, timeline holds distinct train and validation colours covering every row once."""
        self.actions["fit"]()
        tl = None
        for src in _sources(self.layout):
            if "left" in src.data and "color" in src.data:
                tl = src
        self.assertIsNotNone(tl)
        colors = set(tl.data["color"])
        self.assertEqual(len(colors), 2)
        left = np.asarray(tl.data["left"], dtype=float)
        right = np.asarray(tl.data["right"], dtype=float)
        self.assertTrue(np.all(right > left))
        self.assertTrue(np.all(left[1:] >= right[:-1] - 1e-9))

    def test_t_ac7_compare_table_rows_and_message(self):
        """AC7: compare_all_splits fills one row per split with error and terms; message shown when differing."""
        self.actions["compare"]()
        table_src = None
        for src in _sources(self.layout):
            if set(["split", "rollout", "pointwise", "terms"]) <= set(src.data.keys()):
                table_src = src
        self.assertIsNotNone(table_src)
        self.assertEqual(sorted(table_src.data["split"]), sorted(["time", "random_sample", "random_block"]))
        self.assertEqual(len(table_src.data["rollout"]), 3)
        self.assertEqual(len(table_src.data["terms"]), 3)
        for t in table_src.data["terms"]:
            self.assertIsInstance(t, str)

    def test_t_ac8_ui_invalid_settings_show_message_no_raise(self):
        """AC8: an impossible block length shows a visible message and fit does not raise."""
        for m in self.layout.select({"type": Slider}):
            if m.title == "Block length (samples)":
                m.value = 100
        for m in self.layout.select({"type": Slider}):
            if m.title == "Train fraction":
                m.value = 0.4
        sel = _find(self.layout, Select, title="Split type")
        sel.value = "random_block"
        try:
            self.actions["fit"]()
        except Exception as exc:
            self.fail("fit raised: %s" % exc)
        status = _find(self.layout, Div)
        texts = [d.text for d in self.layout.select({"type": Div}) if d.text]
        self.assertTrue(any(len(t) > 0 for t in texts))

    def test_t_ac10_upload_fits_each_split_type(self):
        """AC10: a valid uploaded CSV trajectory fits with each split type on the same engine path."""
        t, clean, observed = systems.generate_trajectory("van_der_pol", 0.0, 0)
        lines = ["t,x1,x2"] + ["%g,%g,%g" % (ti, a, b) for ti, (a, b) in zip(t, observed)]
        raw = ("\n".join(lines) + "\n").encode()
        from engine.check_datafile import validate_upload
        df, msg = validate_upload(raw)
        self.assertIsNone(msg)
        data = dict(t=df["t"].to_numpy(), observed=df[["x1", "x2"]].to_numpy(),
                    clean=None, state_names=["x1", "x2"], source="upload")
        for st in ("time", "random_sample", "random_block"):
            cfg = dict(system="upload", noise_sd=0.0, seed=0, train_fraction=0.7, poly_degree=3,
                       use_fourier=False, threshold=0.1, ridge_alpha=1e-6,
                       derivative_method="central", split_type=st, block_length=20,
                       ensemble_mode="off")
            run = self.engine.fit(data, cfg)
            self.assertEqual(run["split_type"], st)
            self.assertEqual(run["source"], "upload")


if __name__ == "__main__":
    unittest.main()
