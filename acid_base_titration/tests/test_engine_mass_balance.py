"""Engine checks: mass balance, monotonicity, V=0 analytic pH, zero titrant and dilute stress."""
import math
import unittest

import numpy as np

from engine import curve as curve_mod
from engine import indicator as indicator_mod
from engine import equilibrium


def _params(**over):
    p = {"analyte_kind": "acid", "acid_type": "weak", "pka": 4.75,
         "analyte_conc": 0.1, "titrant_conc": 0.1, "analyte_volume_ml": 25.0}
    p.update(over)
    return p


class TestMassBalance(unittest.TestCase):
    def test_tc_eng_mb_mass_balance_and_monotonic(self):
        """AC2,AC6: HA + A- equals initial moles; pH monotonic in volume."""
        c = curve_mod.build_curve(_params())
        total = c["HA_moles"] + c["A_moles"]
        initial = 0.1 * 25.0 / 1000.0
        rel = np.max(np.abs(total - initial)) / initial
        self.assertLessEqual(rel, 1e-9)
        self.assertTrue(np.all(np.diff(c["pH"]) >= -1e-9))

    def test_tc_eng_v0_analytic_weak_acid(self):
        """AC2: pH at V=0 matches h=(-Ka+sqrt(Ka^2+4*Ka*C))/2 within 0.01."""
        ka = 10 ** (-4.75)
        cacid = 0.1
        h = (-ka + math.sqrt(ka * ka + 4 * ka * cacid)) / 2
        expected = -math.log10(h)
        got = curve_mod.build_curve(_params())["pH"][0]
        self.assertLessEqual(abs(got - expected), 0.01)

    def test_tc_eng_zero_titrant_and_empty_indicator(self):
        """AC9: zero titrant volume and empty indicator choice do not crash."""
        c = curve_mod.build_curve(_params())
        ph0 = curve_mod.interpolate_at(c, 0.0)["pH"]
        self.assertTrue(math.isfinite(ph0))
        res = indicator_mod.endpoint_and_band(c, "none")
        self.assertIsNotNone(res)

    def test_tc_eng_dilute_stress_warns(self):
        """AC3,AC9: 0.001 M strong-strong gives pH 7.00 at equivalence and warns that the jump is small."""
        p = _params(acid_type="strong", analyte_conc=0.001, titrant_conc=0.001)
        c = curve_mod.build_curve(p)
        self.assertAlmostEqual(c["pH_eq"], 7.0, delta=0.05)
        self.assertTrue(c.get("warnings"), "expected a small-jump warning")


if __name__ == "__main__":
    unittest.main()
