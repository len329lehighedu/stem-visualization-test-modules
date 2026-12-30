"""AC5: RBF beats linear on ring data."""
import unittest

from engine.data import generate
from engine.model import Engine


class TestEngineKernels(unittest.TestCase):
    def test_t_eng_kernel_ring_01_default(self):
        """AC5: ring seed 0: RBF test >= 0.9, linear test < 0.7."""
        split = Engine().make_split(generate("ring", 1.0, seed=0), 0.3, seed=0)
        rbf = Engine().fit(split, "rbf", 1.0, 1.0)
        lin = Engine().fit(split, "linear", 1.0, 1.0)
        self.assertGreaterEqual(rbf["test_accuracy"], 0.9)
        self.assertLess(lin["test_accuracy"], 0.7)

    def test_t_eng_kernel_ring_01_other_seeds(self):
        """AC5: at least 80% of 10 other seeds meet the RBF/linear thresholds."""
        good = 0
        for seed in range(1, 11):
            split = Engine().make_split(generate("ring", 1.0, seed=seed), 0.3, seed=seed)
            rbf = Engine().fit(split, "rbf", 1.0, 1.0)
            lin = Engine().fit(split, "linear", 1.0, 1.0)
            if rbf["test_accuracy"] >= 0.9 and lin["test_accuracy"] < 0.7:
                good += 1
        self.assertGreaterEqual(good, 8)
