"""Input validation shared by the engine and the tabs.

Each validator raises ValueError with a message the UI can show directly.
"""
import math

LENGTH_MIN = 0.1
LENGTH_MAX = 10.0
ANGLE_MIN = 1.0
ANGLE_MAX = 170.0
TOL_MIN = 0.1
TOL_MAX = 20.0


def _finite(value, name: str) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number.")
    return x


def validate_length(length_m) -> float:
    """Length must be finite and greater than 0 (metres)."""
    x = _finite(length_m, "Length")
    if x <= 0:
        raise ValueError("Length must be greater than 0 m.")
    return x


def validate_angle(theta0_deg) -> float:
    """Starting angle must be finite and between 1 and 170 degrees."""
    x = _finite(theta0_deg, "Starting angle")
    if x < ANGLE_MIN or x > ANGLE_MAX:
        raise ValueError("Starting angle must be between 1 and 170 degrees.")
    return x


def validate_tolerance(tolerance_pct) -> float:
    """Tolerance must be finite and between 0.1 and 20 percent."""
    x = _finite(tolerance_pct, "Tolerance")
    if x < TOL_MIN or x > TOL_MAX:
        raise ValueError("Tolerance must be between 0.1 and 20 percent.")
    return x
