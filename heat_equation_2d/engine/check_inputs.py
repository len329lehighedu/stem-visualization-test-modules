"""Validation of user inputs shared by all tabs."""

import math

BOUNDARIES = ("fixed_cold", "insulated")
N_MIN = 11
N_MAX = 61


def validate_inputs(N, alpha, dt, spot_temperature, spot_radius, boundary):
    """Raise ValueError with a readable message for any invalid value."""
    if isinstance(N, bool) or not isinstance(N, (int, float)) or not float(N).is_integer():
        raise ValueError("grid size must be an integer")
    if not (N_MIN <= int(N) <= N_MAX):
        raise ValueError(f"grid size must be between {N_MIN} and {N_MAX} nodes")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("diffusivity must be a finite number greater than zero")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("time step must be a finite number greater than zero")
    if not math.isfinite(spot_temperature):
        raise ValueError("spot temperature must be a finite number")
    if not math.isfinite(spot_radius) or spot_radius <= 0:
        raise ValueError("spot radius must be a positive number")
    if boundary not in BOUNDARIES:
        raise ValueError("boundary must be 'fixed_cold' or 'insulated'")
    return True
