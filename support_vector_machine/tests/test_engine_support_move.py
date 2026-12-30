"""AC3: moving a non-support point keeps the fit; moving a support vector changes it."""
import unittest

import numpy as np
from sklearn.svm import SVC

from engine import edit
from engine.data import generate
from engine.model import Engine


class TestEngineSupportMove(unittest.TestCase):
    def test_t_eng_support_move_01_non_support_and_support(self):
        """AC3: non-support move leaves fit unchanged; support move changes it, vs independent SVC."""
        for seed in (0, 1, 2):
            data = generate("easy", 1.0, seed=seed)
            split = Engine().make_split(data, 0.3, seed=seed)
            base = Engine().fit(split, "linear", 1.0, 1.0)
            f_all = base["f_all"]
            y = split["label"]
            sv = set(map(int, base["support_indices"]))
            far = [i for i in split["train"] if int(i) not in sv and y[i] * f_all[i] > 1.5]
            if not far:
                continue
            i = int(far[0])
            moved = edit.move_point(split, i, split["x"][i, 0], split["x"][i, 1])
            moved["x"][i] = split["x"][i] + np.array([0.05, 0.0])
            after = Engine().fit(moved, "linear", 1.0, 1.0)
            self.assertLessEqual(np.max(np.abs(after["w"] - base["w"])), 1e-6)
            self.assertLessEqual(abs(after["b"] - base["b"]), 1e-6)
            self.assertEqual(set(map(int, after["support_indices"])), sv)
            # Moved support vector: must change boundary or support set.
            j = int(base["support_indices"][0])
            moved_sv = edit.move_point(split, j, -split["x"][j, 0], -split["x"][j, 1])
            after_sv = Engine().fit(moved_sv, "linear", 1.0, 1.0)
            dw = np.max(np.abs(after_sv["w"] - base["w"]))
            changed = dw > 1e-3 or abs(after_sv["b"] - base["b"]) > 1e-3 or \
                set(map(int, after_sv["support_indices"])) != sv
            self.assertTrue(changed)
            ref = SVC(kernel="linear", C=1.0, tol=1e-8).fit(moved_sv["x"][split["train"]],
                                                             y[split["train"]])
            self.assertLessEqual(np.max(np.abs(ref.coef_[0] - after_sv["w"])), 1e-6)
