"""Validation of typed applicant inputs, shared by the applicant tab and tests."""
import math

import numpy as np

LIMITS = {
    "income_k": (10.0, 200.0),
    "debt_ratio": (0.0, 1.0),
    "years_employed": (0.0, 40.0),
}


def _to_float(name, text):
    """Parse one field; return (value, error)."""
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        return None, f"{name} must be a number."
    if not math.isfinite(value):
        return None, f"{name} must be a finite number."
    lo, hi = LIMITS[name]
    if not lo <= value <= hi:
        return None, f"{name} must be between {lo:g} and {hi:g}."
    return value, None


def parse(income_k, debt_ratio, years_employed, means, sds):
    """Return (z, None) for valid inputs or (None, message) otherwise."""
    values = []
    for name, text in (
        ("income_k", income_k),
        ("debt_ratio", debt_ratio),
        ("years_employed", years_employed),
    ):
        value, error = _to_float(name, text)
        if error:
            return None, error
        values.append(value)
    raw = np.array(values, dtype=float)
    z = (raw - np.asarray(means, dtype=float)) / np.asarray(sds, dtype=float)
    return z, None
