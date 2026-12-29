"""Initial equilibrium at T_ref and the instantaneous stress operations.

All concentrations are in mol/L. Solids are never tracked as concentrations.
"""

import math

from scipy.optimize import brentq

from engine.reactions import get_reaction, k_at


REACTANT_FLOOR = 1e-12  # mol/L; a reactant removed completely gives a huge but finite Q


def q_value(name: str, conc: dict) -> float:
    """Reaction quotient Q = prod c^nu over gas/aqueous species (solids omitted)."""
    rec = get_reaction(name)
    q = 1.0
    for sp, nu in rec["nu"].items():
        c = max(conc.get(sp, 0.0), 0.0)
        if nu < 0:
            c = max(c, REACTANT_FLOOR)  # avoids 0 ** -1 when a reactant is removed completely
        q *= c ** nu
    return float(q)


def base_equilibrium(name: str) -> dict:
    """Equilibrium composition at T_ref, found from the extent of reaction.

    Returns concentrations, K_ref, Q0 and the reference temperature.
    """
    rec = get_reaction(name)
    k = rec["K_ref"]
    if "solids" in rec:
        # The solid has unit activity and is left out of K, so the gas concentration is K itself.
        conc = {"CO2": k}
    else:
        conc = _extent_equilibrium(name, rec, k)
    return {
        "conc": conc,
        "K_ref": k,
        "Q0": q_value(name, conc),
        "T_ref": rec["T_ref"],
    }


def _extent_equilibrium(name: str, rec: dict, k: float) -> dict:
    """Equilibrium of a gas reaction from its starting amounts.

    The extent x moves each species by nu_i * x, so the mass balance holds by construction.
    Q(x) rises from 0 (no products yet) to infinity (a reactant runs out), so there is one
    root. brentq works on log Q, which stays smooth over many decades of concentration.
    """
    nu = rec["nu"]
    init = rec["init"]

    def conc_at(x: float) -> dict:
        return {sp: init[sp] + nu[sp] * x for sp in nu}

    def residual(x: float) -> float:
        return math.log(max(q_value(name, conc_at(x)), 1e-300)) - math.log(k)

    x_lo = -min(init[sp] / nu[sp] for sp in nu if nu[sp] > 0)
    x_hi = min(init[sp] / -nu[sp] for sp in nu if nu[sp] < 0) * (1 - 1e-12)
    if residual(x_lo) * residual(x_hi) > 0:
        raise ValueError(f"No equilibrium extent found for {name}.")
    x = brentq(residual, x_lo, x_hi, xtol=1e-15, rtol=1e-14, maxiter=500)
    return conc_at(x)


def apply_stress(name: str, base: dict, species_change_pct: float, stressed_species: str,
                 temperature_k: float, volume_factor: float,
                 inert_gas_mol_fraction: float) -> dict:
    """Apply one instantaneous stress to the base equilibrium.

    Order: species change, then volume factor (gas species only), then inert gas
    (leaves concentrations unchanged at constant volume). Temperature only sets the
    new K; concentrations are unchanged at constant volume.
    """
    rec = get_reaction(name)
    conc = dict(base["conc"])
    if stressed_species in conc:
        factor = 1.0 + species_change_pct / 100.0
        conc[stressed_species] = max(conc[stressed_species] * factor, 0.0)
    if volume_factor != 1.0:
        gas = set(rec["gas_species"])
        for sp in conc:
            if sp in gas:
                conc[sp] = conc[sp] / volume_factor
    # Inert gas at constant volume: concentrations of reactants and products unchanged.
    new_k = k_at(name, temperature_k)
    return {"conc": conc, "K": new_k, "Q": q_value(name, conc),
            "inert": float(inert_gas_mol_fraction)}
