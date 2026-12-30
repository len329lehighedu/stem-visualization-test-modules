"""AC2: margin width identity and SLSQP cross-check."""
import unittest

import numpy as np
from scipy.optimize import minimize

from engine.data import generate
from engine.model import Engine


class TestEngineMargin(unittest.TestCase):
    def test_t_eng_margin_01_identity(self):
        """AC2: margin width equals 2/||w|| within 1e-6 on easy data."""
        data = generate("easy", 1.0, seed=0)
        split = Engine().make_split(data, 0.3, seed=0)
        model = Engine().fit(split, "linear", 1e6, 1.0)
        expected = 2.0 / np.linalg.norm(model["w"])
        self.assertAlmostEqual(model["margin_width"] / expected, 1.0, delta=1e-6)

    def test_t_eng_margin_01_slsqp(self):
        """AC2: module margin matches primal SLSQP on 30-point subset within 1e-3."""
        data = generate("easy", 1.0, seed=0)
        # The first 15 rows are class -1 and rows 100-114 class +1: a subset with both classes.
        idx = np.r_[0:15, 100:115]
        x, y = data["x"][idx], data["label"][idx].astype(float)
        split = {"x": x, "label": data["label"][idx], "train": np.arange(2, 30),
                 "test": np.array([0, 15])}
        model = Engine().fit(split, "linear", 1e6, 1.0)
        tr = split["train"]
        cons = {"type": "ineq", "fun": lambda p: y[tr] * (x[tr] @ p[:2] + p[2]) - 1.0}
        res = minimize(lambda p: 0.5 * np.dot(p[:2], p[:2]), np.array([1.0, 0.0, 0.0]),
                       constraints=[cons], method="SLSQP", options={"maxiter": 500})
        w_ref = res.x[:2]
        margin_ref = 2.0 / np.linalg.norm(w_ref)
        self.assertLess(abs(model["margin_width"] - margin_ref) / margin_ref, 1e-3)
