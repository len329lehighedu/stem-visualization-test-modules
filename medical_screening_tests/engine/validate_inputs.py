"""Boundary validation for slider and select input, shared by all tabs."""

from __future__ import annotations

import math


def validate_percent(value, name: str) -> int:
    """Return value as an integer percent in 0-100.

    Accepts ints, integral floats and numeric strings. Rejects NaN, missing,
    non-numeric and out-of-range values with a readable ValueError.
    """
    if value is None:
        raise ValueError(f"{name} is missing; choose a value from 0 to 100.")
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number from 0 to 100, not a boolean.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number from 0 to 100, got {value!r}.") from None
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"{name} must be a finite number from 0 to 100.")
    if number < 0 or number > 100:
        raise ValueError(f"{name} must be between 0 and 100, got {value!r}.")
    if number != int(number):
        raise ValueError(f"{name} must be a whole percent, got {value!r}.")
    return int(number)
