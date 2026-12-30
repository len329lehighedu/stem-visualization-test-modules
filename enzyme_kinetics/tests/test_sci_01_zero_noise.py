"""AC3: zero-noise oracle for both estimation methods."""
import unittest

import numpy as np

from engine import fitting, model

TRUE_VMAX = 100.0
TRUE_KM = 10.0


class TestZeroNoiseOracle(unittest.TestCase):
    def setUp(self):
        # 8 log-spaced points spanning 0.1 Km to 10 Km, as in the planned oracle case.
        self.S = np.logspace(np.log10(0.1 * TRUE_KM), np.log10(10.0 * TRUE_KM), 8)
        self.v = model.michaelis_menten(self.S, TRUE_VMAX, TRUE_KM)

    def test_t_sci_01_zero_noise_both_methods_within_one_percent(self):
        """AC3: with zero noise, direct and Lineweaver-Burk both recover Vmax and Km within 1%."""
        direct = fitting.fit_direct(self.S, self.v)
        lb = fitting.fit_lineweaver_burk(self.S, self.v)
        self.assertEqual(lb["status"], "valid")
        for name, est in (("direct", direct), ("lb", lb)):
            rel_vmax = abs(est["vmax"] - TRUE_VMAX) / TRUE_VMAX
            rel_km = abs(est["km"] - TRUE_KM) / TRUE_KM
            self.assertLessEqual(rel_vmax, 0.01, msg="%s Vmax relative error %.3g" % (name, rel_vmax))
            self.assertLessEqual(rel_km, 0.01, msg="%s Km relative error %.3g" % (name, rel_km))


if __name__ == "__main__":
    unittest.main()
