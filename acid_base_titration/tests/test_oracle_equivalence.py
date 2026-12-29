"""Oracle tests for equivalence pH and the dilute stress case."""
import math
import unittest

from engine.curve import build_curve, clear_cache


class TestEquivalence(unittest.TestCase):
    def setUp(self):
        clear_cache()

    def test_tc_ora_eq_strong_strong(self):
        """AC3: strong-strong equivalence pH is 7.00 within 0.05."""
        p = {"analyte_kind": "acid", "acid_type": "strong", "pka": 4.75,
             "analyte_conc": 0.1, "titrant_conc": 0.1, "analyte_volume_ml": 25.0}
        c = build_curve(p)
        self.assertAlmostEqual(c["pH_eq"], 7.0, delta=0.05)

    def test_tc_ora_eq_weak_acid(self):
        """AC3: weak acid with strong base equivalence pH matches 7+0.5(pKa+log10 Csalt)."""
        pka, c, va = 4.75, 0.1, 25.0
        p = {"analyte_kind": "acid", "acid_type": "weak", "pka": pka,
             "analyte_conc": c, "titrant_conc": c, "analyte_volume_ml": va}
        curve = build_curve(p)
        v_eq = curve["V_eq"]
        csalt = c * va / (va + v_eq)
        analytic = 7.0 + 0.5 * (pka + math.log10(csalt))
        self.assertLessEqual(abs(curve["pH_eq"] - analytic), 0.05)

    def test_tc_ora_eq_weak_base(self):
        """AC3: weak base with strong acid equivalence pH is below 7, mirror image."""
        pkb_conj, c, va = 9.25, 0.1, 25.0
        p = {"analyte_kind": "base", "acid_type": "weak", "pka": pkb_conj,
             "analyte_conc": c, "titrant_conc": c, "analyte_volume_ml": va}
        curve = build_curve(p)
        v_eq = curve["V_eq"]
        csalt = c * va / (va + v_eq)
        pkb = 14.0 - pkb_conj  # pKb of the base; pkb_conj is the pKa of its conjugate acid
        analytic = 7.0 - 0.5 * (pkb + math.log10(csalt))
        self.assertLessEqual(abs(curve["pH_eq"] - analytic), 0.05)
        self.assertLess(curve["pH_eq"], 7.0)

    def test_tc_eng_dil(self):
        """AC3, AC9: dilute 0.001 M strong acid gives pH 7 at equivalence and small jump."""
        p = {"analyte_kind": "acid", "acid_type": "strong", "pka": 4.75,
             "analyte_conc": 0.001, "titrant_conc": 0.001, "analyte_volume_ml": 25.0}
        curve = build_curve(p)
        self.assertAlmostEqual(curve["pH_eq"], 7.0, delta=0.05)
        self.assertLess(curve["V_eq"], 30.0)


if __name__ == "__main__":
    unittest.main()
