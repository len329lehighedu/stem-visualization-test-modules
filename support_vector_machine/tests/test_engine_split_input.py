"""AC6: disjoint splits, readable input errors, reproducibility and support count bound."""
import unittest

import numpy as np

from engine.check_input import validate_points, validate_split
from engine.data import generate
from engine.model import Engine


class TestEngineSplitInput(unittest.TestCase):
    def test_t_eng_split_input_01_disjoint(self):
        """AC6: train and test indices are disjoint and both accuracies are reported."""
        split = Engine().make_split(generate("overlap", 1.0, seed=0), 0.3, seed=0)
        self.assertEqual(len(set(split["train"]) & set(split["test"])), 0)
        model = Engine().fit(split, "linear", 1.0, 1.0)
        self.assertIn("train_accuracy", model)
        self.assertIn("test_accuracy", model)

    def test_t_eng_input_err_01_readable(self):
        """AC6: NaN, non-numeric and bad labels raise readable ValueError; empty class rejected."""
        with self.assertRaises(ValueError):
            validate_points([(float("nan"), 0.0, 1)])
        with self.assertRaises(ValueError):
            validate_points([("a", 0.0, 1)])
        with self.assertRaises(ValueError):
            validate_points([(0.0, 0.0, 0)])
        with self.assertRaises(ValueError):
            validate_split(np.array([1, 1, 1]), np.array([1, -1]))

    def test_t_eng_single_class_01_error(self):
        """AC6: one-class training set raises ValueError and no fit is returned."""
        split = {"x": np.zeros((4, 2)), "label": np.array([1, 1, 1, -1]),
                 "train": np.array([0, 1, 2]), "test": np.array([3])}
        with self.assertRaises(ValueError):
            Engine().fit(split, "linear", 1.0, 1.0)

    def test_t_eng_repro_01_seed(self):
        """AC6/AC7: same seed reproduces results; support count <= training size."""
        s1 = Engine().make_split(generate("overlap", 1.0, seed=0), 0.3, seed=0)
        s2 = Engine().make_split(generate("overlap", 1.0, seed=0), 0.3, seed=0)
        m1 = Engine().fit(s1, "linear", 1.0, 1.0)
        m2 = Engine().fit(s2, "linear", 1.0, 1.0)
        self.assertEqual(m1["test_accuracy"], m2["test_accuracy"])
        self.assertLessEqual(m1["support_count"], len(s1["train"]))
