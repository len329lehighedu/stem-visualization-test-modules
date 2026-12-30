"""Substrate designs and noisy measurement simulation."""
import numpy as np

from engine.model import michaelis_menten

DESIGNS = (
    "spread around Km",
    "low only",
    "high only",
    "log-spaced wide",
    "evenly to 3 Km",
)


def substrate_grid(design, km, n_points):
    """Return n_points strictly positive substrate concentrations for a design.

    The design decides where the points sit relative to Km, which controls
    how well Vmax and Km are pinned down.
    """
    if n_points < 4 or n_points > 30:
        raise ValueError("Number of points must be between 4 and 30.")
    if design == "spread around Km":
        S = np.logspace(np.log10(0.1 * km), np.log10(10.0 * km), n_points)
    elif design == "low only":
        S = np.linspace(0.05 * km, 0.5 * km, n_points)
    elif design == "high only":
        S = np.linspace(5.0 * km, 20.0 * km, n_points)
    elif design == "log-spaced wide":
        S = np.logspace(np.log10(0.05 * km), np.log10(20.0 * km), n_points)
    elif design == "evenly to 3 Km":
        S = np.linspace(0.1 * km, 3.0 * km, n_points)
    else:
        raise ValueError("Unknown substrate design: %s" % design)
    return S


def measure(S, vmax, km, noise_sd, noise_model, rng):
    """Return noisy rates at substrate S.

    Multiplicative noise scales with the rate; additive noise uses a constant
    spread of noise_sd*Vmax, so small rates can become non-positive.
    """
    true_v = michaelis_menten(S, vmax, km)
    z = rng.standard_normal(np.shape(true_v))
    if noise_model == "multiplicative":
        return true_v * (1.0 + noise_sd * z)
    if noise_model == "additive":
        return true_v + noise_sd * vmax * z
    raise ValueError("Unknown noise model: %s" % noise_model)
