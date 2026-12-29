"""Input validation and bed edge cases (AC5, AC7, AC8)."""
import unittest

from engine.validate import validate_beds, validate_seed, validate_guess
from engine.settings import OutbreakSettings
from engine.simulate import run_outbreak
from engine.metrics import protected_flags
from engine.town import build_town


class TestValidate(unittest.TestCase):
    def test_tc_eng_08_beds_edges(self):
        """T-ENG-08 AC5: beds accept 1..100 and reject 0, -3, 101, 2.5, 'abc', None."""
        self.assertEqual(validate_beds(1), 1)
        self.assertEqual(validate_beds(100), 100)
        self.assertEqual(validate_beds("15"), 15)
        for bad in (0, -3, 101, 2.5, "abc", None):
            with self.assertRaises(ValueError):
                validate_beds(bad)

    def test_tc_eng_09_huge_beds_no_overflow(self):
        """T-ENG-09 AC5: beds 100 gives zero overflow days."""
        res = run_outbreak(OutbreakSettings(hospital_beds=100), seed=1)
        self.assertEqual(res.overflow_days, 0)

    def test_tc_eng_10_protected_none_at_zero_coverage(self):
        """T-ENG-10 AC3: no protected flags at coverage 0."""
        res = run_outbreak(OutbreakSettings(vaccination_coverage=0.0), seed=1)
        flags = protected_flags(res, build_town(7, "spatial"))
        self.assertFalse(flags.any())

    def test_tc_eng_11_seed_validation(self):
        """T-ENG-11 AC7: seeds 0..99999 accepted; -1, 100000, 1.5, text rejected."""
        self.assertEqual(validate_seed(0), 0)
        self.assertEqual(validate_seed(99999), 99999)
        for bad in (-1, 100000, 1.5, "x"):
            with self.assertRaises(ValueError):
                validate_seed(bad)

    def test_tc_ui_07_guess_validation(self):
        """T-UI-07 AC8: guesses must be non-negative integers."""
        self.assertEqual(validate_guess("42"), 42)
        for bad in (-5, "x"):
            with self.assertRaises(ValueError):
                validate_guess(bad)
