"""Engine: the single API used by the tabs. Caches base equilibria per reaction."""

from engine import equilibrium, kinetics, reactions, shift, validate

DISTURB_PCT = 50.0  # the standard change of the tricky cases: +50 % of the last species


class Engine:
    """Chemical equilibrium engine. Stateless except for the base-equilibrium cache."""

    def __init__(self):
        self._base: dict = {}

    def reactions(self) -> list[str]:
        """Built-in reaction names in table order."""
        return reactions.reaction_names()

    def base_equilibrium(self, reaction: str) -> dict:
        """Equilibrium at T_ref, computed once per reaction and cached."""
        validate.check_reaction(reaction)
        if reaction not in self._base:
            self._base[reaction] = equilibrium.base_equilibrium(reaction)
        return self._base[reaction]

    def k_at(self, reaction: str, temperature_k: float) -> float:
        """K(T) for a reaction."""
        validate.check_reaction(reaction)
        return reactions.k_at(reaction, temperature_k)

    def k_curve(self, reaction: str, temperature_k: float | None = None) -> dict:
        """60-point K(T) grid and the current temperature marker."""
        validate.check_reaction(reaction)
        t_now = reactions.get_reaction(reaction)["T_ref"] if temperature_k is None else temperature_k
        return reactions.k_curve(reaction, t_now)

    def stress(self, reaction: str, species_change_pct: float, stressed_species: str,
               temperature_k: float, volume_factor: float,
               inert_gas_mol_fraction: float) -> dict:
        """Validate and apply a stress to the base equilibrium."""
        validate.check_reaction(reaction)
        validate.check_species_change(species_change_pct)
        if stressed_species is not None and stressed_species != "":
            validate.check_species(reaction, stressed_species)
        validate.check_temperature(reaction, temperature_k)
        validate.check_volume(volume_factor)
        validate.check_inert(inert_gas_mol_fraction)
        base = self.base_equilibrium(reaction)
        return equilibrium.apply_stress(reaction, base, species_change_pct,
                                        stressed_species, temperature_k,
                                        volume_factor, inert_gas_mol_fraction)

    def simulate(self, reaction: str, post_stress: dict, catalyst: bool) -> dict:
        """Time course from the post-stress state to the new equilibrium."""
        validate.check_reaction(reaction)
        return kinetics.simulate_course(reaction, post_stress["conc"], post_stress["K"], catalyst)

    def shift(self, reaction: str, q: float, k: float, change: str) -> dict:
        """Direction and reason sentence for a Q-versus-K state."""
        direction = shift.shift_direction(q, k)
        return {"direction": direction,
                "sentence": shift.reason_sentence(reaction, direction, change, q, k)}

    def rule_direction(self, reaction: str, change: dict) -> str:
        """Independent rule-table direction for oracle comparison."""
        validate.check_reaction(reaction)
        return shift.rule_direction(reaction, change)

    def run_disturb(self, reaction: str, species_change_pct: float, stressed_species: str,
                    temperature_k: float, volume_factor: float,
                    inert_gas_mol_fraction: float, catalyst: bool) -> dict:
        """Full Disturb run: stress, time course, shift, Q/K bar and K curve."""
        post = self.stress(reaction, species_change_pct, stressed_species, temperature_k,
                           volume_factor, inert_gas_mol_fraction)
        sim = self.simulate(reaction, post, catalyst)
        q = post["Q"]
        k = post["K"]
        rec = reactions.get_reaction(reaction)
        change = shift.describe_change(reaction, stressed_species, species_change_pct,
                                       temperature_k, rec["T_ref"], volume_factor,
                                       inert_gas_mol_fraction, catalyst)
        result = self.shift(reaction, q, k, change)
        return {
            "stress": post,
            "simulation": sim,
            "direction": result["direction"],
            "shift_text": shift.shift_text(result["direction"]),
            "sentence": result["sentence"],
            "Q": q,
            "K": k,
            "k_curve": self.k_curve(reaction, temperature_k),
            "base": self.base_equilibrium(reaction),
        }

    def run_compare(self, reaction: str, volume_factor: float) -> dict:
        """Compression or expansion on one reaction, plus the shift table for all reactions."""
        validate.check_reaction(reaction)
        validate.check_volume(volume_factor)
        post = self.stress(reaction, 0.0, None, reactions.get_reaction(reaction)["T_ref"],
                           volume_factor, 0.0)
        sim = self.simulate(reaction, post, False)
        rows = []
        for name in self.reactions():
            rule = shift.rule_direction(name, {"kind": "volume", "volume_factor": volume_factor})
            eng = self.stress(name, 0.0, None, reactions.get_reaction(name)["T_ref"],
                              volume_factor, 0.0)
            direction = shift.shift_direction(eng["Q"], eng["K"])
            rows.append({"reaction": name, "direction": direction, "rule": rule})
        return {"simulation": sim, "post": post, "rows": rows, "base": self.base_equilibrium(reaction)}

    def run_tricky(self, reaction: str, catalyst: bool, inert_gas_mol_fraction: float,
                   volume_factor: float = 0.5) -> dict:
        """Tricky cases. Returns before and after time courses, table rows and a solid flag.

        Gas reactions: a +50 % change of the last species is run without the catalyst and
        inert gas ("before") and with the chosen settings ("after"). Inert gas at constant
        volume changes no concentration, so it must not change the time course.
        Solid case: the equilibrium is compressed by volume_factor; [CO2] must return to K
        because the solid is not in K.
        """
        validate.check_reaction(reaction)
        validate.check_inert(inert_gas_mol_fraction)
        validate.check_volume(volume_factor)
        if reaction == reactions.SOLID_CASE:
            return self._tricky_solid(catalyst, volume_factor)
        return self._tricky_gas(reaction, catalyst, inert_gas_mol_fraction)

    def _tricky_gas(self, reaction: str, catalyst: bool, inert: float) -> dict:
        """Gas case: the disturbance with and without the chosen catalyst and inert gas."""
        rec = reactions.get_reaction(reaction)
        t_ref = rec["T_ref"]
        species = list(rec["nu"])[-1]
        disturbed = self.stress(reaction, DISTURB_PCT, species, t_ref, 1.0, 0.0)
        with_case = self.stress(reaction, DISTURB_PCT, species, t_ref, 1.0, inert)
        before = self.simulate(reaction, disturbed, False)
        after = self.simulate(reaction, with_case, catalyst)
        rows = [
            {"quantity": "K (mol/L)", "before": disturbed["K"], "after": with_case["K"]},
            {"quantity": "Q just after the change", "before": disturbed["Q"], "after": with_case["Q"]},
            {"quantity": "shift", "before": _shift_of(disturbed), "after": _shift_of(with_case)},
            {"quantity": "catalyst", "before": "off", "after": "on" if catalyst else "off"},
            {"quantity": "inert gas (mol per mol)", "before": 0.0, "after": float(inert)},
            {"quantity": f"final [{species}] (mol/L)", "before": before["final"][species],
             "after": after["final"][species]},
            {"quantity": "time to 99 % (s)", "before": before["t99"], "after": after["t99"]},
        ]
        return {"before": before, "after": after, "rows": rows, "solid": False}

    def _tricky_solid(self, catalyst: bool, volume_factor: float) -> dict:
        """Solid case: compression of CaCO3(s) <=> CaO(s) + CO2(g) and the return to K."""
        name = reactions.SOLID_CASE
        t_ref = reactions.get_reaction(name)["T_ref"]
        pre = self.stress(name, 0.0, None, t_ref, 1.0, 0.0)
        post = self.stress(name, 0.0, None, t_ref, volume_factor, 0.0)
        before = self.simulate(name, pre, False)
        after = self.simulate(name, post, catalyst)
        rows = [
            {"quantity": "K (mol/L)", "before": pre["K"], "after": post["K"]},
            {"quantity": "Q just after the change", "before": pre["Q"], "after": post["Q"]},
            {"quantity": "shift", "before": _shift_of(pre), "after": _shift_of(post)},
            {"quantity": "final [CO2] (mol/L)", "before": before["final"]["CO2"],
             "after": after["final"]["CO2"]},
            {"quantity": "solid in K expression", "before": "no", "after": "no"},
        ]
        return {"before": before, "after": after, "rows": rows, "solid": True}


def _shift_of(state: dict) -> str:
    """Display text of the shift that a stressed state would cause."""
    return shift.shift_text(shift.shift_direction(state["Q"], state["K"]))
