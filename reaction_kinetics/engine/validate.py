"""Single validator for all control inputs, shared by every tab."""
from __future__ import annotations

import math

SHORT_SPAN_MESSAGE = "Time span is short: fewer than about one half-life, plots will look alike."


def _check_number(name, value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number")
    return v


def validate_inputs(**controls):
    """Check control values; raise ValueError with a readable message.

    Recognized keys: temperature (> 0 K), k (> 0), rate_constant (> 0),
    activation_energy (>= 0 kJ/mol), preexponential (> 0), a0 (> 0),
    noise (>= 0), t_end (> 0), order (0, 1 or 2).
    """
    for key, value in controls.items():
        if key == "temperature":
            v = _check_number("Temperature", value)
            if v <= 0:
                raise ValueError("Temperature must be above 0 K.")
        elif key in ("k", "rate_constant"):
            v = _check_number("Rate constant", value)
            if v <= 0:
                raise ValueError("Rate constant k must be above 0.")
        elif key == "activation_energy":
            v = _check_number("Activation energy", value)
            if v < 0:
                raise ValueError("Activation energy must not be below 0.")
        elif key == "preexponential":
            v = _check_number("Pre-exponential factor", value)
            if v <= 0:
                raise ValueError("Pre-exponential factor A must be above 0.")
        elif key == "a0":
            v = _check_number("Initial concentration", value)
            if v <= 0:
                raise ValueError("Initial concentration must be above 0.")
        elif key == "noise":
            v = _check_number("Noise sd", value)
            if v < 0:
                raise ValueError("Noise sd must not be below 0.")
        elif key == "t_end":
            v = _check_number("End time", value)
            if v <= 0:
                raise ValueError("End time must be above 0.")
        elif key == "order":
            if int(value) not in (0, 1, 2):
                raise ValueError("Order must be 0, 1 or 2.")
    return None


def check_span(t_end, half_life_s):
    """Return a warning string when the span is shorter than one half-life."""
    if t_end < half_life_s:
        return SHORT_SPAN_MESSAGE
    return ""
