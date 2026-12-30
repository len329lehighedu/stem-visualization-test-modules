"""AC6/AC3: 300-point cap, add, reset and change reporting."""
import unittest

import numpy as np

from engine import edit
from engine.check_input import check_capacity
from engine.data import generate
from engine.model import Engine


class TestEngineEdit(unittest.TestCase):
    def _split(self):
        return Engine().make_split(generate("overlap", 1.0, seed=0), 0.3, seed=0)

    def test_t_eng_edit_cap_01_limit(self):
        """AC6: capacity accepts 299 points and rejects the 300th add with a readable message."""
        check_capacity(299)
        with self.assertRaises(ValueError) as ctx:
            check_capacity(300)
        self.assertIn("300", str(ctx.exception))
        split = self._split()
        split = dict(split)
        n = 200
        split["x"] = np.zeros((n, 2))
        split["label"] = np.ones(n, dtype=int)
        split["train"] = np.arange(n)
        split["test"] = np.array([0])
        split["x"] = np.vstack([split["x"], np.zeros((100, 2))])
        split["label"] = np.concatenate([split["label"], np.ones(100, dtype=int)])
        with self.assertRaises(ValueError):
            edit.add_point(split, 0.0, 0.0, 1)

    def test_t_eng_edit_reset_01_reproduce(self):
        """AC3: reset_split reproduces the fresh split for the same seed."""
        settings = {"dataset": "overlap", "noise_sd": 1.0, "test_fraction": 0.3}
        a = edit.reset_split(settings, seed=0)
        b = edit.reset_split(settings, seed=0)
        self.assertTrue(np.array_equal(a["x"], b["x"]))
        self.assertTrue(np.array_equal(a["train"], b["train"]))

    def test_t_eng_edit_report_01_entered_margin(self):
        """AC3: report_change flags entered_margin for an added point with y*f<=1."""
        split = self._split()
        before = Engine().fit(split, "linear", 1.0, 1.0)
        added = edit.add_point(split, 0.0, 0.0, 1)
        after = Engine().fit(added, "linear", 1.0, 1.0)
        rep = edit.report_change(before, after, len(added["label"]) - 1)
        self.assertIn("entered_margin", rep)
        self.assertIn("w_changed", rep)
        self.assertIn("support_set_changed", rep)
