"""Arrhenius engine tests."""
import math
import unittest

from engine.arrhenius import rate_constant, arrhenius_fit, R_GAS


class TestArrheniusEngine(unittest.TestCase):
    def test_tc_eng_05_rate_constant_formula(self):
        """AC3: k equals A exp(-Ea/(R T)); pinned value at 300 K, Ea 50 kJ/mol."""
        k = rate_constant(300, 50, 1e8)
        self.assertAlmostEqual(k, 1e8 * math.exp(-50000 / (8.314 * 300)), delta=0.5)
        self.assertAlmostEqual(k, 0.1967488662, delta=0.5)

    def test_tc_eng_05_slope_recovery(self):
        """AC3: fitted slope within 0.5% of -Ea/R for Ea in {20,50,100} kJ/mol."""
        for ea in (20, 50, 100):
            fit = arrhenius_fit(ea, 1e8)
            expected = -ea * 1000.0 / R_GAS
            self.assertLess(abs(fit["slope"] - expected) / abs(expected), 0.005)
            self.assertAlmostEqual(fit["ea_kj"], ea, delta=0.005 * ea)

    def test_tc_eng_05_pinned_slope(self):
        """AC3: arr_line slope at Ea=50 kJ/mol is -6013.952369."""
        fit = arrhenius_fit(50, 1e8)
        self.assertAlmostEqual(fit["slope"], -6013.952369, delta=0.005 * 6013.952369)

    def test_tc_eng_05_invalid_inputs(self):
        """AC5: invalid temperature, k-related and Ea inputs raise ValueError."""
        with self.assertRaises(ValueError):
            rate_constant(0, 50, 1e8)
        with self.assertRaises(ValueError):
            rate_constant(300, -1, 1e8)
        with self.assertRaises(ValueError):
            rate_constant(300, 50, 0)


if __name__ == "__main__":
    unittest.main()
