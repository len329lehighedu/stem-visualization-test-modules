"""Tests for initial equilibrium, stresses and the time course."""

import math
import unittest

import numpy as np
from scipy.optimize import brentq

from engine import equilibrium, reactions
from engine.engine import Engine


class TestEquilibrium(unittest.TestCase):
    def setUp(self):
        self.eng = Engine()

    def test_tc_eng_02_base_q0_equals_k(self):
        """AC2: Q0 equals K within 1e-6 for each reaction; N2O4 quadratic matches brentq."""
        for name in reactions.reaction_names():
            base = self.eng.base_equilibrium(name)
            self.assertLess(abs(base["Q0"] / base["K_ref"] - 1.0), 1e-6, name)
        base = self.eng.base_equilibrium("N2O4 ⇌ 2NO2")
        total = reactions.get_reaction("N2O4 ⇌ 2NO2")["init"]["N2O4"]
        k = reactions.get_reaction("N2O4 ⇌ 2NO2")["K_ref"]
        # K = [NO2]^2 / [N2O4] with nitrogen balance [N2O4] + [NO2]/2 = total.
        root = brentq(lambda y: y * y - k * (total - y / 2.0), 0.0, total, xtol=1e-14)
        self.assertAlmostEqual(base["conc"]["NO2"], root, places=9)

    def test_tc_eng_04_final_matches_root(self):
        """AC1,AC2: final concentrations within 1% of the root-found equilibrium."""
        for name in reactions.reaction_names():
            post = self.eng.stress(name, 50.0 if name != reactions.SOLID_CASE else 0.0,
                                   reactions.get_reaction(name)["nu"] and
                                   list(reactions.get_reaction(name)["nu"].keys())[-1],
                                   reactions.get_reaction(name)["T_ref"], 1.0, 0.0)
            sim = self.eng.simulate(name, post, False)
            for sp, value in sim["final"].items():
                k_now = post["K"]
                target = self._equilibrium_target(name, post, k_now)
                if target is None:
                    continue
                self.assertLess(abs(value - target[sp]) / max(target[sp], 1e-12), 0.01, (name, sp))
            self.assertLess(abs(sim["final"] and
                                equilibrium.q_value(name, sim["final"]) / post["K"] - 1.0), 0.01)

    def _equilibrium_target(self, name, post, k):
        if name == "N2O4 ⇌ 2NO2":
            # Nitrogen atoms are conserved: [N2O4] + [NO2]/2 is the same before and after the run.
            conserved = post["conc"]["N2O4"] + post["conc"]["NO2"] / 2.0
            target_no2 = brentq(lambda y: y * y - k * (conserved - y / 2.0), 0.0, 2.0 * conserved,
                                xtol=1e-14)
            return {"N2O4": conserved - target_no2 / 2.0, "NO2": target_no2}
        if name == reactions.SOLID_CASE:
            return {"CO2": k}
        return None

    def test_tc_eng_05_timecourse_shape(self):
        """AC2: 400 points, t[0]=0, strictly increasing; finite and non-negative; jump at t=0."""
        post = self.eng.stress("N2O4 ⇌ 2NO2", 50.0, "NO2", 298.0, 1.0, 0.0)
        sim = self.eng.simulate("N2O4 ⇌ 2NO2", post, False)
        self.assertEqual(len(sim["t"]), 400)
        self.assertEqual(sim["t"][0], 0.0)
        self.assertTrue(np.all(np.diff(sim["t"]) > 0))
        for key in sim:
            if key.startswith("c_"):
                self.assertTrue(np.all(np.isfinite(sim[key])))
                self.assertTrue(np.all(sim[key] >= 0))
                self.assertAlmostEqual(sim[key][0], post["conc"][key[2:]], delta=1e-9)

    def test_tc_eng_12_remove_all_species(self):
        """E12: removing 100% of a species stays finite and non-negative."""
        post = self.eng.stress("N2O4 ⇌ 2NO2", -100.0, "NO2", 298.0, 1.0, 0.0)
        sim = self.eng.simulate("N2O4 ⇌ 2NO2", post, False)
        self.assertTrue(np.all(np.isfinite(sim["c_NO2"])))
        self.assertTrue(np.all(sim["c_NO2"] >= 0))

    def test_tc_eng_13_extreme_volume(self):
        """E13: volume factor 0.25 and 4.0 stay finite and non-negative."""
        for f in (0.25, 4.0):
            post = self.eng.stress("N2O4 ⇌ 2NO2", 0.0, None, 298.0, f, 0.0)
            sim = self.eng.simulate("N2O4 ⇌ 2NO2", post, False)
            for key in sim:
                if key.startswith("c_"):
                    self.assertTrue(np.all(np.isfinite(sim[key])))
                    self.assertTrue(np.all(sim[key] >= 0))

    def test_tc_eng_14_zero_stress_flat(self):
        """E14: zero stress gives no shift and a flat time plot."""
        for name in reactions.reaction_names():
            rec = reactions.get_reaction(name)
            res = self.eng.run_disturb(name, 0.0, list(rec["nu"].keys())[-1], rec["T_ref"],
                                       1.0, 0.0, False)
            self.assertEqual(res["direction"], "none", name)
            sim = res["simulation"]
            for key in sim:
                if key.startswith("c_"):
                    self.assertLess(np.max(np.abs(sim[key] - sim[key][0])), 1e-6, name)

    def test_tc_eng_16_determinism(self):
        """E16: identical calls give bitwise identical arrays."""
        a = self.eng.run_disturb("N2O4 ⇌ 2NO2", 50.0, "NO2", 298.0, 1.0, 0.0, False)
        b = self.eng.run_disturb("N2O4 ⇌ 2NO2", 50.0, "NO2", 298.0, 1.0, 0.0, False)
        self.assertTrue(np.array_equal(a["simulation"]["t"], b["simulation"]["t"]))
        for key in a["simulation"]:
            if key.startswith("c_"):
                self.assertTrue(np.array_equal(a["simulation"][key], b["simulation"][key]))

    def test_tc_sm_magnitude_sanity(self):
        """S7: N2O4 at T_ref has NO2 and N2O4 of order 0.01 to 0.1 mol/L; K near 0.005."""
        base = self.eng.base_equilibrium("N2O4 ⇌ 2NO2")
        self.assertTrue(0.01 <= base["conc"]["NO2"] <= 0.1)
        self.assertTrue(0.01 <= base["conc"]["N2O4"] <= 0.1)
        self.assertAlmostEqual(base["K_ref"], 0.005, places=6)
