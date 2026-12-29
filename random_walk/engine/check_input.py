"""Validation of slider values with readable error messages."""

import math

N_WALKERS_MIN = 10
N_WALKERS_MAX = 5000
STEP_SIZE_MIN = 0.1
STEP_SIZE_MAX = 5.0
ANIMATION_MIN = 1
ANIMATION_MAX = 60


def _to_float(value, name):
    """Convert a raw value to float or raise a readable error."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}.")
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return number


def validate_sliders(n_walkers, step_size, animation_speed):
    """Raise ValueError with a visible message if any slider value is invalid."""
    n = _to_float(n_walkers, "Number of walkers")
    if n != int(n) or not (N_WALKERS_MIN <= n <= N_WALKERS_MAX):
        raise ValueError(
            f"Number of walkers must be an integer from {N_WALKERS_MIN} to {N_WALKERS_MAX}."
        )
    s = _to_float(step_size, "Step size")
    if not (STEP_SIZE_MIN <= s <= STEP_SIZE_MAX):
        raise ValueError(
            f"Step size must be from {STEP_SIZE_MIN} to {STEP_SIZE_MAX}."
        )
    a = _to_float(animation_speed, "Animation speed")
    if not (ANIMATION_MIN <= a <= ANIMATION_MAX):
        raise ValueError(
            f"Animation speed must be from {ANIMATION_MIN} to {ANIMATION_MAX} steps per second."
        )
