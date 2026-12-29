"""Built-in reaction table and the van 't Hoff equilibrium constant K(T).

Values are illustrative typical numbers, labelled as such in the module.
K is a concentration constant (Kc) in mol/L units.
"""

import math

import numpy as np

R = 8.314  # J/(mol K)

# Each reaction: stoichiometry nu (negative = reactant, positive = product),
# species list with phase, solid flag, enthalpy in kJ/mol, K_ref at T_ref,
# temperature range, time scale kf_base (1/s) and the starting amounts ("init", mol/L).
REACTIONS = {
    "N2O4 ⇌ 2NO2": {
        "species": ["N2O4", "NO2"],
        "nu": {"N2O4": -1, "NO2": 2},
        "phase": {"N2O4": "g", "NO2": "g"},
        "dH_kJ": 57.0,
        "K_ref": 0.005,
        "T_ref": 298.0,
        "T_range": (198.0, 498.0),
        "kf_base": 1.0,
        "init": {"N2O4": 0.1, "NO2": 0.0},
        "gas_species": ["N2O4", "NO2"],
        "dn_gas": 1,
    },
    "N2 + 3H2 ⇌ 2NH3": {
        "species": ["N2", "H2", "NH3"],
        "nu": {"N2": -1, "H2": -3, "NH3": 2},
        "phase": {"N2": "g", "H2": "g", "NH3": "g"},
        "dH_kJ": -92.0,
        "K_ref": 60.0,
        "T_ref": 500.0,
        "T_range": (400.0, 700.0),
        "kf_base": 1.0,
        "init": {"N2": 0.5, "H2": 1.5, "NH3": 0.0},
        "gas_species": ["N2", "H2", "NH3"],
        "dn_gas": -2,
    },
    "H2 + I2 ⇌ 2HI": {
        "species": ["H2", "I2", "HI"],
        "nu": {"H2": -1, "I2": -1, "HI": 2},
        "phase": {"H2": "g", "I2": "g", "HI": "g"},
        "dH_kJ": -10.0,
        "K_ref": 50.0,
        "T_ref": 700.0,
        "T_range": (500.0, 900.0),
        # Faster than the others: the rate is second order in small concentrations, so at 1.0 it
        # took about 40 model seconds to settle and the time plot was still moving at the horizon.
        "kf_base": 5.0,
        "init": {"H2": 0.1, "I2": 0.1, "HI": 0.0},
        "gas_species": ["H2", "I2", "HI"],
        "dn_gas": 0,
    },
    "CaCO3(s) ⇌ CaO(s) + CO2(g)": {
        "species": ["CO2"],
        "nu": {"CO2": 1},
        "phase": {"CO2": "g"},
        "solids": ["CaCO3", "CaO"],
        "dH_kJ": 178.0,
        "K_ref": 0.004,
        "T_ref": 1100.0,
        "T_range": (900.0, 1300.0),
        "kf_base": 1.0,
        "gas_species": ["CO2"],
        "dn_gas": 1,
    },
}

SOLID_CASE = "CaCO3(s) ⇌ CaO(s) + CO2(g)"
N_GRID = 60


def reaction_names() -> list[str]:
    """Return built-in reaction names in table order."""
    return list(REACTIONS.keys())


def get_reaction(name: str) -> dict:
    """Return the reaction record, raising ValueError for unknown names."""
    if name not in REACTIONS:
        raise ValueError(f"Unknown reaction '{name}'. Choose one of: {', '.join(REACTIONS)}.")
    return REACTIONS[name]


def k_at(name: str, temperature_k: float) -> float:
    """Equilibrium constant K(T) from the van 't Hoff relation with fixed dH.

    K(T) = K_ref * exp(-dH/R * (1/T - 1/T_ref)). Constant dH is an approximation.
    """
    rec = get_reaction(name)
    if temperature_k <= 0:
        raise ValueError("Temperature must be positive.")
    dh = rec["dH_kJ"] * 1000.0
    return float(rec["K_ref"] * math.exp(-dh / R * (1.0 / temperature_k - 1.0 / rec["T_ref"])))


def k_curve(name: str, current_t: float) -> dict:
    """Return a 60-point K(T) grid over the reaction T range plus the current point."""
    rec = get_reaction(name)
    t_grid = np.linspace(rec["T_range"][0], rec["T_range"][1], N_GRID)
    k_vals = np.array([k_at(name, float(t)) for t in t_grid])
    return {
        "T": t_grid,
        "K": k_vals,
        "current_T": float(current_t),
        "current_K": k_at(name, float(current_t)),
    }
