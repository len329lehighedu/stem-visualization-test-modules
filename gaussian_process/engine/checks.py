"""Input validation shared by all tabs."""
import math

LENGTH_MIN, LENGTH_MAX = 5.0, 150.0
NOISE_MIN, NOISE_MAX = 0.005, 0.5
T_MIN, T_MAX = 280.0, 400.0
MAX_MEASUREMENTS = 15


def _finite(value, name):
    """Return float(value) or raise ValueError if not a finite number."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number.")
    return x


def validate_settings(length_scale, noise_sd):
    """Check length scale (5-150 K) and noise sd (0.005-0.5)."""
    length = _finite(length_scale, "Length scale")
    noise = _finite(noise_sd, "Noise sd")
    if length <= 0:
        raise ValueError("Length scale must be greater than 0 K.")
    if not LENGTH_MIN <= length <= LENGTH_MAX:
        raise ValueError(f"Length scale must be between {LENGTH_MIN:g} and {LENGTH_MAX:g} K.")
    if noise < 0:
        raise ValueError("Noise sd cannot be negative.")
    if not NOISE_MIN <= noise <= NOISE_MAX:
        raise ValueError(f"Noise sd must be between {NOISE_MIN:g} and {NOISE_MAX:g} rate units.")
    return length, noise


def validate_temperature(T):
    """Check a temperature lies in 280-400 K and is finite."""
    value = _finite(T, "Temperature")
    if not T_MIN <= value <= T_MAX:
        raise ValueError(f"Temperature must be between {T_MIN:g} and {T_MAX:g} K.")
    return value
