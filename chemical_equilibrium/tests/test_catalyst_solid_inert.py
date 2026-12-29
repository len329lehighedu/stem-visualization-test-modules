"""Tests for the catalyst, inert gas and solid cases.

AC6 covers three misconceptions: a catalyst changes only the rate, inert gas at
constant volume does not shift the composition, and a solid is left out of K.
"""

import unittest

from engine import reactions
from engine.engine import Engine


class TestCatalystSolidInert(unittest.TestCase):
    def setUp(self):
        self.eng = Engine()

    def test_tc_eng_06_catalyst(self):
        """AC6: catalyst leaves final levels and K unchanged; t99 ratio 8 to 12."""
        name = "N2 + 3H2 ⇌ 2NH3"
        rec = reactions.get_reaction(name)
        post = self.eng.stress(name, 0.0, "NH3", rec["T_ref"], 1.0, 0.0)
        base_run = self.eng.simulate(name, post, False)
        cat_run = self.eng.simulate(name, post, True)
        for sp in base_run["final"]:
            self.assertLess(abs(base_run["final"][sp] - cat_run["final"][sp]) /
                            max(abs(base_run["final"][sp]), 1e-12), 1e-6)
        ratio = base_run["t99"] / cat_run["t99"]
        self.assertGreaterEqual(ratio, 8.0)
        self.assertLessEqual(ratio, 12.0)

    def test_tc_eng_08_inert_gas_no_shift(self):
        """AC6: inert gas at constant volume gives Q=K and no shift, for each reaction."""
        for name in reactions.reaction_names():
            rec = reactions.get_reaction(name)
            post = self.eng.stress(name, 0.0, list(rec["nu"].keys())[-1], rec["T_ref"], 1.0, 1.0)
            self.assertAlmostEqual(post["Q"] / post["K"], 1.0, places=6, msg=name)

    def test_tc_eng_07_solid_case(self):
        """AC6: a solid is absent from K, its amount does not move the equilibrium,
        and after a volume stress the CO2 level returns to K within 1%."""
        name = reactions.SOLID_CASE
        rec = reactions.get_reaction(name)
        # The solid species is not a key of the stoichiometry, so it cannot enter K.
        self.assertNotIn("CaCO3", rec["nu"])
        self.assertNotIn("CaO", rec["nu"])
        base = self.eng.base_equilibrium(name)
        self.assertAlmostEqual(base["conc"]["CO2"], base["K_ref"], places=12)
        # Tricky-case path: the solid case runs and reports its before and after levels.
        res = self.eng.run_tricky(name, False, 0.0, 0.5)
        self.assertTrue(res["solid"])
        self.assertAlmostEqual(res["before"]["final"]["CO2"], base["K_ref"], places=12)
        # Volume stress on the solid case: CO2 relaxes back to the new K within 1%.
        post_vol = self.eng.stress(name, 0.0, None, rec["T_ref"], 0.5, 0.0)
        sim = self.eng.simulate(name, post_vol, False)
        self.assertLess(abs(sim["final"]["CO2"] / post_vol["K"] - 1.0), 0.01)


if __name__ == "__main__":
    unittest.main()
