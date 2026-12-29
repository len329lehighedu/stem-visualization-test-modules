"""Shared input validation for every tab."""

import math

from engine.well import Engine


def _as_float(value, name):
    """Convert a raw input to a finite float or raise a readable ValueError."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def validate_inputs(V0, L, n=1):
    """Validate depth, width and state index.

    Returns (V0, L, n) with n clipped to 1..N for the given well. Raises
    ValueError with a readable message for any bad value.
    """
    V0 = _as_float(V0, "Well depth V0")
    L = _as_float(L, "Well width L")
    if V0 <= 0:
        raise ValueError("Well depth V0 must be greater than zero")
    if L <= 0:
        raise ValueError("Well width L must be greater than zero")
    try:
        n_value = float(n)
    except (TypeError, ValueError):
        raise ValueError(f"State n must be a number, got {n!r}")
    if math.isnan(n_value) or math.isinf(n_value):
        raise ValueError("State n must be finite")
    solution = Engine().solve(V0, L)
    n_int = int(round(n_value))
    n_int = max(1, min(n_int, solution.N))
    return V0, L, n_int
