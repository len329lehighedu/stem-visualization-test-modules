"""Tests for the van 't Hoff K(T) function and validation ranges."""

import unittest

import numpy as np

from engine import reactions, validate
from engine.engine import Engine


class TestReactions(unittest.TestCase):
    def test_tc_eng_01_k_slope_and_tref(self):
        """AC7: ln K vs 1/T slope equals -dH/R within 1%; K(T_ref) equals K_ref."""
        for name in reactions.reaction_names():
            rec = reactions.get_reaction(name)
            self.assertAlmostEqual(reactions.k_at(name, rec["T_ref"]), rec["K_ref"], places=12)
            t_grid = np.linspace(rec["T_range"][0], rec["T_range"][1], 40)
            x = 1.0 / t_grid
            y = np.log([reactions.k_at(name, float(t)) for t in t_grid])
            slope = np.polyfit(x, y, 1)[0]
            expected = -rec["dH_kJ"] * 1000.0 / reactions.R
            self.assertLess(abs(slope / expected - 1.0), 0.01, name)

    def test_tc_eng_09_k_curve_monotonic(self):
        """AC7: K monotonic in T with direction set by the sign of dH; grid has 60 points."""
        for name in reactions.reaction_names():
            rec = reactions.get_reaction(name)
            kc = reactions.k_curve(name, rec["T_ref"])
            self.assertEqual(len(kc["T"]), 60)
            diffs = np.diff(kc["K"])
            if rec["dH_kJ"] > 0:
                self.assertTrue(np.all(diffs > 0), name)
            else:
                self.assertTrue(np.all(diffs < 0), name)
            self.assertAlmostEqual(kc["current_T"], rec["T_ref"])

    def test_tc_ac8_validation_ranges(self):
        """AC8: out-of-range control values raise ValueError with readable text."""
        with self.assertRaises(ValueError):
            validate.check_species_change(500)
        with self.assertRaises(ValueError):
            validate.check_volume(0)
        with self.assertRaises(ValueError):
            validate.check_volume(-1.0)
        with self.assertRaises(ValueError):
            validate.check_inert(3.0)
        with self.assertRaises(ValueError):
            validate.check_reaction("unknown")
        rec = reactions.get_reaction("N2O4 ⇌ 2NO2")
        with self.assertRaises(ValueError):
            validate.check_temperature("N2O4 ⇌ 2NO2", rec["T_ref"] + 1000)
        validate.check_volume(1.0)
        validate.check_species_change(0.0)

    def test_tc_eng_11_invalid_inputs_raise(self):
        """E11: invalid inputs to run_disturb raise ValueError."""
        eng = Engine()
        with self.assertRaises(ValueError):
            eng.run_disturb("N2O4 ⇌ 2NO2", 500, "NO2", 298.0, 1.0, 0.0, False)
        with self.assertRaises(ValueError):
            eng.run_disturb("N2O4 ⇌ 2NO2", 0, "NO2", 298.0, 0.0, 0.0, False)
        with self.assertRaises(ValueError):
            eng.run_disturb("not a reaction", 0, "NO2", 298.0, 1.0, 0.0, False)
