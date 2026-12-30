"""AC4: margin non-increasing and train accuracy non-decreasing with C on overlap."""
import unittest

from engine.data import generate
from engine.model import Engine

C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)


class TestEngineCSweep(unittest.TestCase):
    def test_t_eng_sweep_c_01_monotone(self):
        """AC4: overlap, linear: margin non-increasing (1e-9), train accuracy non-decreasing."""
        split = Engine().make_split(generate("overlap", 1.0, seed=0), 0.3, seed=0)
        margins, accs = [], []
        for c in C_VALUES:
            m = Engine().fit(split, "linear", c, 1.0)
            margins.append(m["margin_width"])
            accs.append(m["train_accuracy"])
        for a, b in zip(margins, margins[1:]):
            self.assertLessEqual(b, a + 1e-9)
        for a, b in zip(accs, accs[1:]):
            self.assertGreaterEqual(b, a)
