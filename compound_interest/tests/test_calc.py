"""Engine oracle tests for the compound interest module."""
import unittest
from decimal import Decimal, getcontext

import numpy as np

from engine import calc

getcontext().prec = 50


def _oracle_lump(P, r_pct, n):
    return Decimal(str(P)) * (Decimal(1) + Decimal(str(r_pct)) / Decimal(100)) ** n


def _oracle_annuity(M, r_pct, n):
    r = Decimal(str(r_pct)) / Decimal(100)
    i = (Decimal(1) + r) ** (Decimal(1) / Decimal(12)) - Decimal(1)
    return Decimal(str(M)) * ((Decimal(1) + i) ** (12 * n) - Decimal(1)) / i


class TestCalc(unittest.TestCase):
    def test_tc_eng_01_lump_sum_closed_form(self):
        """AC1: fv_lump(1000, 5, 10) equals 1000*1.05^10 within 0.01."""
        self.assertAlmostEqual(calc.fv_lump(1000, 5, 10), float(_oracle_lump(1000, 5, 10)), delta=0.01)
        self.assertAlmostEqual(calc.fv_lump(1000, 5, 10), 1628.894627, delta=0.01)

    def test_tc_eng_02_lump_sum_direction(self):
        """AC1: higher rate or horizon gives a higher balance."""
        self.assertGreater(calc.fv_lump(1000, 6, 10), calc.fv_lump(1000, 5, 10))
        self.assertGreater(calc.fv_lump(1000, 5, 11), calc.fv_lump(1000, 5, 10))

    def test_tc_eng_03_annuity_closed_form(self):
        """AC2: fv_annuity(100, 5, 10) is about 15,436 within 0.01 of the Decimal oracle."""
        expected = float(_oracle_annuity(100, 5, 10))
        self.assertAlmostEqual(calc.fv_annuity(100, 5, 10), expected, delta=0.01)
        self.assertAlmostEqual(calc.fv_annuity(100, 5, 10), 15436.31613, delta=0.01)

    def test_tc_eng_04_curve_endpoints(self):
        """AC2: balance_curves endpoints match closed forms."""
        c = calc.balance_curves(1000, 100, 5, 10, "compound")
        self.assertAlmostEqual(c["lump_sum"].iloc[-1], float(_oracle_lump(1000, 5, 10)), delta=0.01)
        self.assertAlmostEqual(c["monthly"].iloc[-1], float(_oracle_annuity(100, 5, 10)), delta=0.01)

    def test_tc_eng_05_fair_rules(self):
        """AC3: equal total paid-in gives M=P/(12n); equal monthly keeps entered M."""
        M, total = calc.fair_monthly(1200, 10, "equal_total_paid_in", 100)
        self.assertAlmostEqual(M, 1200 / 120.0, places=9)
        self.assertAlmostEqual(total, 1200.0, places=6)
        M2, _ = calc.fair_monthly(1200, 10, "equal_monthly_amount", 100)
        self.assertAlmostEqual(M2, 100.0, places=9)

    def test_tc_eng_06_split_sums(self):
        """AC4: deposits plus interest equals balance within 0.01."""
        c = calc.balance_curves(1000, 100, 5, 10, "compound")
        dep, intr = calc.split_balance(float(c["lump_sum"].iloc[-1]), 1000)
        self.assertAlmostEqual(dep + intr, float(c["lump_sum"].iloc[-1]), delta=0.01)
        self.assertTrue(np.allclose(c["deposits_lump"] + c["interest_lump"], c["lump_sum"], atol=0.01))

    def test_tc_eng_07_real_value(self):
        """AC5: real_value(1628.89, 4, 10) about 1100; below nominal when inflation > 0."""
        self.assertAlmostEqual(calc.real_value(1628.89, 4, 10), 1100.419719, delta=0.01)
        self.assertLess(calc.real_value(1000, 4, 10), 1000)
        self.assertAlmostEqual(calc.real_value(1000, 0, 10), 1000.0, places=9)

    def test_tc_eng_08_fisher(self):
        """AC6: real_return(5, 4) equals 1.05/1.04 - 1 within 1e-9."""
        self.assertAlmostEqual(calc.real_return(5, 4), 1.05 / 1.04 - 1, delta=1e-9)

    def test_tc_eng_09_simple_linear_compound_above(self):
        """AC7: simple curve linear; compound at or above simple for t>=1 when r>0."""
        t = np.arange(0, 11, dtype=float)
        simple = np.array([calc.fv_simple(1000, 5, x) for x in t])
        self.assertLess(np.max(np.abs(np.diff(simple, 2))), 1e-9)
        comp = np.array([calc.fv_lump(1000, 5, x) for x in t])
        self.assertTrue(np.all(comp[1:] >= simple[1:] - 1e-9))

    def test_tc_eng_10_early_vs_late_seeded(self):
        """AC8: early start >= late start on 200 seeded sets, strictly for r>0."""
        rng = np.random.default_rng(0)
        for _ in range(200):
            P = float(rng.uniform(1, 10000))
            r = float(rng.uniform(0.1, 20))
            n = int(rng.integers(2, 50))
            delay = n // 2
            early, late = calc.early_late(P, r, n, delay, "lump")
            self.assertGreaterEqual(early[-1], late[-1])
            self.assertGreater(early[-1], late[-1])

    def test_tc_eng_11_year_table_recurrence(self):
        """AC10: year_table satisfies lump and monthly recurrences at each row."""
        t = calc.year_table(1000, 100, 5, 10)
        i = calc.monthly_rate(5)
        for k in range(1, len(t)):
            self.assertAlmostEqual(t["lump_sum"].iloc[k], t["lump_sum"].iloc[k - 1] * 1.05, places=7)
            expected = t["monthly"].iloc[k - 1] * (1 + i) ** 12 + 100 * ((1 + i) ** 12 - 1) / i
            self.assertAlmostEqual(t["monthly"].iloc[k], expected, places=6)

    def test_tc_eng_13_zero_rate(self):
        """AC1,AC2: r=0 gives balances 1000 and 12000 for P=1000, M=100, n=10."""
        self.assertAlmostEqual(calc.fv_lump(1000, 0, 10), 1000.0, places=9)
        self.assertAlmostEqual(calc.fv_annuity(100, 0, 10), 12000.0, places=9)
        c = calc.balance_curves(1000, 100, 0, 10, "compound")
        self.assertAlmostEqual(c["monthly"].iloc[-1], 12000.0, places=6)

    def test_tc_eng_14_zero_inputs(self):
        """AC1,AC2: P=0 and M=0 give valid zero-balance outputs."""
        c = calc.balance_curves(0, 0, 5, 10, "compound")
        self.assertTrue(np.all(c["lump_sum"] == 0))
        self.assertTrue(np.all(c["monthly"] == 0))

    def test_tc_eng_15_determinism(self):
        """AC1,AC2,AC4,AC5,AC8: same inputs give identical outputs."""
        a = calc.balance_curves(1000, 100, 5, 10, "compound")
        b = calc.balance_curves(1000, 100, 5, 10, "compound")
        self.assertTrue(a.equals(b))
        self.assertEqual(calc.real_value(1628.89, 4, 10), calc.real_value(1628.89, 4, 10))


if __name__ == "__main__":
    unittest.main()
