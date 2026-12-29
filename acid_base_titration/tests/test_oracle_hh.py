"""Oracle tests: Henderson-Hasselbalch, half-equivalence and starting pH.

Closed-form formulas are written here independently of the engine.
"""
import math
import unittest

from engine.curve import build_curve, clear_cache
from engine.equilibrium import solve_ph


def _hh_params(pka, conc=0.1, kind="acid"):
    return {"analyte_kind": kind, "acid_type": "weak", "pka": pka,
            "analyte_conc": conc, "titrant_conc": conc, "analyte_volume_ml": 25.0}


class TestHenderson(unittest.TestCase):
    def setUp(self):
        clear_cache()

    def test_tc_ora_hh_buffer_ratio(self):
        """AC6: buffer region ratio 0.1 to 10 for pKa 4.75 at 0.1 M within 0.05 of HH."""
        pka, c, va, ct = 4.75, 0.1, 25.0, 0.1
        ka = 10.0 ** (-pka)
        v_eq = c * va / ct
        for ratio in (0.1, 0.5, 1.0, 2.0, 10.0):
            # n_A-/n_HA = ratio with n_A- = ct*V/1000 (base added) and n_HA = c*va/1000 - that
            frac = ratio / (1.0 + ratio)  # fraction of V_eq that is titrated
            v = frac * v_eq
            n_base = ct * v
            n_acid = c * va - n_base
            hh = pka + math.log10(n_base / n_acid)
            pH = solve_ph("acid", "weak", ka, c, va, ct, v)
            self.assertLessEqual(abs(pH - hh), 0.05, msg="ratio %g" % ratio)

    def test_tc_ora_half_equivalence(self):
        """AC3: half-equivalence pH equals pKa within 0.05 for weak acid (pKa 3 to 11)."""
        for pka in (3.0, 4.75, 7.0, 11.0):
            curve = build_curve(_hh_params(pka))
            self.assertLessEqual(abs(curve["pH_half"] - pka), 0.05, msg="pKa %g" % pka)

    def test_tc_ora_start(self):
        """AC2: starting pH matches analytic weak-acid formula within 0.01."""
        for pka in (4.75,):
            c = 0.1
            ka = 10.0 ** (-pka)
            h = (-ka + math.sqrt(ka * ka + 4 * ka * c)) / 2.0
            analytic = -math.log10(h)
            curve = build_curve(_hh_params(pka, conc=c))
            self.assertLessEqual(abs(curve["pH"][0] - analytic), 0.01)

    def test_tc_eng_v0(self):
        """AC2: pH at V=0 matches h=(-Ka+sqrt(Ka^2+4KaC))/2 within 0.01."""
        ka = 10.0 ** (-4.75)
        c = 0.1
        h = (-ka + math.sqrt(ka * ka + 4 * ka * c)) / 2.0
        pH = solve_ph("acid", "weak", ka, c, 25.0, 0.1, 0.0)
        self.assertLessEqual(abs(pH - (-math.log10(h))), 0.01)

    def test_tc_eng_mb(self):
        """AC2: pH rises monotonically with volume on the curve."""
        curve = build_curve(_hh_params(4.75))
        diffs = curve["pH"][1:] - curve["pH"][:-1]
        self.assertTrue((diffs >= -1e-9).all())


if __name__ == "__main__":
    unittest.main()
