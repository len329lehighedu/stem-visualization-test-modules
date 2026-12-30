"""AC3, AC2, AC6: fitting tests."""
import unittest

import numpy as np

from engine import fitting, simulate, model


class TestFitting(unittest.TestCase):
    def setUp(self):
        self.S = np.logspace(np.log10(1.0), np.log10(100.0), 8)
        self.v = model.michaelis_menten(self.S, 100.0, 10.0)

    def test_t_eng_06_direct_fit_noise_free(self):
        """AC3: direct fit recovers Vmax=100, Km=10 within 1%."""
        d = fitting.fit_direct(self.S, self.v)
        self.assertLess(abs(d["vmax"] - 100) / 100, 0.01)
        self.assertLess(abs(d["km"] - 10) / 10, 0.01)

    def test_t_eng_07_lb_fit_noise_free(self):
        """AC3: Lineweaver-Burk recovers Vmax and Km within 1% and is valid."""
        lb = fitting.fit_lineweaver_burk(self.S, self.v)
        self.assertEqual(lb["status"], "valid")
        self.assertLess(abs(lb["vmax"] - 100) / 100, 0.01)
        self.assertLess(abs(lb["km"] - 10) / 10, 0.01)

    def test_t_eng_09_additive_negative_points_dropped(self):
        """AC2, AC4: additive noise with v<=0 points: LB drops and counts them."""
        v = self.v.copy()
        v[0] = -1.0
        lb = fitting.fit_lineweaver_burk(self.S, v)
        self.assertGreater(lb["n_dropped"], 0)
        self.assertIn(lb["status"], ("valid", "invalid"))

    def test_t_eng_15_degenerate_vmax_does_not_crash(self):
        """AC6: degenerate data where Vmax hits a bound does not crash."""
        v = np.full_like(self.S, 1.0)
        d = fitting.fit_direct(self.S, v)
        self.assertTrue(np.isfinite(d["vmax"]))

    def test_t_eng_16_reciprocal_points_drop_nonpositive(self):
        """AC4, AC8: reciprocal points keep 1/S and 1/v for v>0, count the rest."""
        v = np.array([10.0, -2.0, 5.0, 0.0])
        S = np.array([1.0, 2.0, 4.0, 8.0])
        pts = fitting.reciprocal_points(S, v)
        self.assertEqual(pts["n_dropped"], 2)
        np.testing.assert_allclose(pts["x"], [1.0, 0.25])
        np.testing.assert_allclose(pts["y"], [0.1, 0.2])
        self.assertTrue(np.all(np.isfinite(pts["y"])))


if __name__ == "__main__":
    unittest.main()
