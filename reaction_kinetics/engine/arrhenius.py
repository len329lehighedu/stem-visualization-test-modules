"""Arrhenius rate constant and the ln k versus 1/T fit."""
from __future__ import annotations

import numpy as np
from scipy.stats import linregress

from engine.validate import validate_inputs

R_GAS = 8.314  # J/(mol K)


def rate_constant(temperature_k, ea_kj, pre_exp):
    """k = A exp(-Ea/(R T)), with Ea given in kJ/mol and converted to J/mol."""
    validate_inputs(temperature=temperature_k, activation_energy=ea_kj,
                    preexponential=pre_exp)
    ea_j = float(ea_kj) * 1000.0
    return float(pre_exp * np.exp(-ea_j / (R_GAS * float(temperature_k))))


def arrhenius_fit(ea_kj, pre_exp, temps=(280, 295, 310, 325, 340)):
    """Compute k at each temperature and fit ln k against 1/T.

    Returns the points, the fitted slope and intercept, R-squared, and the
    activation energy recovered as -slope * R in kJ/mol.
    """
    validate_inputs(activation_energy=ea_kj, preexponential=pre_exp)
    temps = np.asarray(temps, dtype=float)
    validate_inputs(temperature=float(temps.min()))
    k = np.array([rate_constant(T, ea_kj, pre_exp) for T in temps])
    inv_t = 1.0 / temps
    ln_k = np.log(k)
    res = linregress(inv_t, ln_k)
    return {
        "temps": temps,
        "k": k,
        "inv_t": inv_t,
        "ln_k": ln_k,
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r2": float(res.rvalue ** 2),
        "ea_kj": float(-res.slope * R_GAS / 1000.0),
    }
