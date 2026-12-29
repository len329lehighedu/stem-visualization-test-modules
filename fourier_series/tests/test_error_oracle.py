"""Error checks: MSE decreases with N, error persists near the jump."""
import unittest

import numpy as np

from engine import fourier_series as fs


class TestErrorOracle(unittest.TestCase):
    """AC2, AC8: MSE and pointwise error behaviour."""

    def test_tc_eng_04_partial_sum_converges_away_from_jumps(self):
        """AC2: at N=1000 the error away from jumps is small; max error falls from N=5 to 1000."""
        x = np.linspace(-np.pi, np.pi, 4001)
        away = np.abs(np.abs(x) - np.pi) >= 0.5
        away &= np.abs(x) >= 0.5
        tgt = fs.target("square", x)
        err_1000 = np.abs(tgt - fs.partial_sum("square", 1000, x))[away]
        err_5 = np.abs(tgt - fs.partial_sum("square", 5, x))[away]
        self.assertLess(err_1000.max(), 1e-2)
        self.assertLess(err_1000.max(), err_5.max())

    def test_tc_eng_08_mse_decreases_with_N(self):
        """AC8: MSE never grows with N over (1,2,5,10,50,100,1000); strictly falls for sawtooth and for square over odd N (square has b_even=0, so N=1 and N=2 are equal); <1e-3 at N=1000 square."""
        grid = np.linspace(-np.pi, np.pi, 20001)
        vals = [fs.mse("square", n, grid) for n in (1, 2, 5, 10, 50, 100, 1000)]
        self.assertTrue(all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)))
        vals = [fs.mse("sawtooth", n, grid) for n in (1, 2, 5, 10, 50, 100, 1000)]
        self.assertTrue(all(vals[i] > vals[i + 1] for i in range(len(vals) - 1)))
        odd = [fs.mse("square", n, grid) for n in (1, 3, 5, 11, 51, 101, 999)]
        self.assertTrue(all(odd[i] > odd[i + 1] for i in range(len(odd) - 1)))
        self.assertLess(fs.mse("square", 1000, grid), 1e-3)

    def test_error_persists_near_jump(self):
        """AC8: max error in +-0.5 rad around the jump does not fall below 0.15 of the jump for N>=20."""
        x = np.linspace(np.pi - 0.5, np.pi + 0.5, 4001)
        for n in (20, 100, 1000):
            err = np.abs(fs.target("square", x) - fs.partial_sum("square", n, x)).max()
            self.assertGreaterEqual(err, 0.15 * 2.0)


if __name__ == "__main__":
    unittest.main()
