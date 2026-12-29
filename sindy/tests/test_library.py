"""Library tests: term sets follow degree and the trig toggle; found equations use library terms only."""
import unittest

import numpy as np

from engine import systems
from engine.derivatives import true_derivatives
from engine.library import build_library
from engine.model import Engine
from engine.stlsq import stlsq


class TestLibrary(unittest.TestCase):

    def test_tc_eng_15_degree_one_has_no_cubic(self):
        """AC7: degree 1 Van der Pol never contains the cubic term y*x^2."""
        data = Engine().load_builtin("van_der_pol", 0.0)
        _theta, names = build_library(data["states"], 1, False, data["names"])
        self.assertNotIn("x^2 y", names)
        dxdt = true_derivatives("van_der_pol", data["states"])
        theta, names = build_library(data["states"], 1, False, data["names"])
        xi = stlsq(theta, dxdt, 0.05)
        self.assertEqual(xi.shape[0], len(names))
        self.assertFalse(any("x^2 y" in n for n in names))

    def test_tc_eng_16_trig_toggle(self):
        """AC7: use_trig False adds no sin or cos terms; True adds them with matching names."""
        data = Engine().load_builtin("damped_spring", 0.0)
        _t0, names0 = build_library(data["states"], 3, False, data["names"])
        theta1, names1 = build_library(data["states"], 3, True, data["names"])
        self.assertFalse(any("sin" in n or "cos" in n for n in names0))
        self.assertEqual(theta1.shape[1], len(names1))
        self.assertIn("sin(x)", names1)
        self.assertIn("cos(v)", names1)

    def test_tc_eng_17_names_aligned_and_degree_five(self):
        """AC7: term names align with columns; degree 5 with 3 states does not crash."""
        data = Engine().load_builtin("lorenz", 0.0)
        theta, names = build_library(data["states"], 5, False, data["names"])
        self.assertEqual(theta.shape[1], len(names))
        self.assertTrue(np.all(np.isfinite(theta)))

    def test_found_terms_are_library_terms(self):
        """AC7: a discovered equation only has coefficients for library terms."""
        engine = Engine()
        data = engine.load_builtin("van_der_pol", 0.0)
        run = engine.fit(data, 2, False, 5, 0.05, 0.7)
        self.assertEqual(run["xi_raw"].shape[0], len(run["term_names"]))
        self.assertFalse(any("x^2 y" == n for n in run["term_names"]))


if __name__ == "__main__":
    unittest.main()
