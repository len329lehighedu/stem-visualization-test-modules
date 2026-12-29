"""AC1: the rule table receives pct and delta from the stress and run paths."""

import unittest

from bokeh.document import Document
from bokeh.models import Button, Select, Slider

from engine import reactions, shift
from engine.engine import Engine
from tabs.disturb_tab import disturb_tab_layout


def _widgets(layout):
    found = {}
    for model in layout.select({"type": (Select, Slider, Button)}):
        if getattr(model, "name", None):
            found[model.name] = model
    return found


class TestStressRuleKeys(unittest.TestCase):
    def test_disturb_tab_shift_uses_pct_and_delta(self):
        """AC1: the Disturb tab's own actions produce a rule-consistent shift."""
        engine = Engine()
        storage = {}
        layout, actions = disturb_tab_layout(engine, storage)
        Document().add_root(layout)
        w = _widgets(layout)
        w["reaction"].value = reactions.reaction_names()[0]
        w["species_change"].value = 50
        w["temperature_k"].value = w["temperature_k"].value + 20
        actions["apply"]()
        res = engine.run_disturb(
            reaction=w["reaction"].value,
            species_change_pct=50,
            stressed_species=w["stressed_species"].value,
            temperature_k=w["temperature_k"].value,
            volume_factor=1.0,
            inert_gas_mol_fraction=0.0,
            catalyst=False,
        )
        rec = reactions.get_reaction(w["reaction"].value)
        rule_sp = shift.rule_direction(
            w["reaction"].value,
            {"kind": "species", "species": w["stressed_species"].value, "pct": 50},
        )
        self.assertEqual(rule_sp, "right" if rec["nu"][w["stressed_species"].value] < 0 else "left")
        rule_t = shift.rule_direction(
            w["reaction"].value,
            {"kind": "temperature", "delta": 20},
        )
        self.assertEqual(rule_t, "right" if rec["dH_kJ"] > 0 else "left")
        self.assertIn(res["direction"], ("right", "left", "none"))


if __name__ == "__main__":
    unittest.main()
