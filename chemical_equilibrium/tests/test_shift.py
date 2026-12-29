"""Tests for the shift rule and its agreement with the independent rule table."""

import unittest

import numpy as np

from engine import reactions, shift
from engine.engine import Engine


class TestShift(unittest.TestCase):
    def test_tc_eng_03_shift_rule_grid(self):
        """AC1: Q<K right, Q>K left, |Q/K-1|<1e-3 none, on a synthetic grid."""
        for k in (0.005, 1.0, 60.0):
            for ratio in np.linspace(0.1, 10.0, 50):
                direction = shift.shift_direction(ratio * k, k)
                if abs(ratio - 1.0) < 1e-3:
                    self.assertEqual(direction, "none")
                elif ratio < 1.0:
                    self.assertEqual(direction, "right")
                else:
                    self.assertEqual(direction, "left")

    def test_tc_eng_10_direction_full_grid(self):
        """AC1: engine direction equals rule table on the full grid (both directions)."""
        eng = Engine()
        for name in reactions.reaction_names():
            rec = reactions.get_reaction(name)
            species = [s for s in rec["nu"].keys()]
            for sp in species:
                for pct in (-50.0, 50.0):
                    res = eng.stress(name, pct, sp, rec["T_ref"], 1.0, 0.0)
                    got = shift.shift_direction(res["Q"], res["K"])
                    rule = shift.rule_direction(name, {"kind": "species", "species": sp, "pct": pct})
                    self.assertEqual(got, rule, (name, sp, pct))
            for dt in (-20.0, 30.0):
                res = eng.stress(name, 0.0, species[0], rec["T_ref"] + dt, 1.0, 0.0)
                got = shift.shift_direction(res["Q"], res["K"])
                rule = shift.rule_direction(name, {"kind": "temperature", "delta": dt})
                self.assertEqual(got, rule, (name, dt))
            for f in (0.5, 2.0):
                res = eng.stress(name, 0.0, species[0], rec["T_ref"], f, 0.0)
                got = shift.shift_direction(res["Q"], res["K"])
                rule = shift.rule_direction(name, {"kind": "volume", "volume_factor": f})
                if name == reactions.SOLID_CASE:
                    continue
                self.assertEqual(got, rule, (name, f))

    def test_tc_ac3_reason_names_change(self):
        """AC3: the reason sentence names the specific change made."""
        eng = Engine()
        res = eng.run_disturb("N2O4 ⇌ 2NO2", 50.0, "NO2", 298.0, 1.0, 0.0, False)
        self.assertIn("NO2", res["sentence"])
        self.assertIn("50", res["sentence"])
        self.assertIn(res["direction"] if res["direction"] != "none" else "no net shift",
                      res["sentence"])
