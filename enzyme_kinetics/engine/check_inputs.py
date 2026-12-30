"""Input validation shared by all tabs. Raises readable ValueError messages."""
import numpy as np


def validate(S=None, n_points=None, ki=None, I=None, vmax=None, km=None, noise_sd=None):
    """Check user settings; raise ValueError with a readable message when invalid."""
    if S is not None:
        S = np.asarray(S, dtype=float)
        if S.size == 0 or np.any(~np.isfinite(S)) or np.any(S <= 0):
            raise ValueError("Substrate concentrations must be positive numbers.")
    if n_points is not None and (n_points < 4 or n_points > 30):
        raise ValueError("Number of points must be between 4 and 30.")
    if ki is not None and ki <= 0:
        raise ValueError("Inhibition constant Ki must be greater than 0.")
    if I is not None and I < 0:
        raise ValueError("Inhibitor concentration must be zero or positive.")
    if vmax is not None and vmax <= 0:
        raise ValueError("Vmax must be greater than 0.")
    if km is not None and km <= 0:
        raise ValueError("Km must be greater than 0.")
    if noise_sd is not None and noise_sd < 0:
        raise ValueError("Noise SD must be zero or positive.")


def validate_sketch(S, v):
    """Check learner sketch points: S > 0, v >= 0, finite, non-empty.

    Returns (S, v) as float arrays in the order given.
    """
    try:
        S_arr = np.asarray(S, dtype=float)
        v_arr = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Sketch values must be numbers.")
    if S_arr.size == 0 or S_arr.size != v_arr.size:
        raise ValueError("Add at least one sketch point before revealing.")
    if np.any(~np.isfinite(S_arr)) or np.any(~np.isfinite(v_arr)):
        raise ValueError("Sketch values must be finite numbers.")
    if np.any(S_arr <= 0):
        raise ValueError("Sketch substrate values must be greater than 0.")
    if np.any(v_arr < 0):
        raise ValueError("Sketch rate values must be zero or positive.")
    return S_arr, v_arr
