"""Input validation shared by all tabs (AC4)."""
import math

TOWN_TYPES = ("simple", "structured")


def _number(name, value):
    """Convert a user value to float or raise a readable error."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}.")
    if math.isnan(x) or math.isinf(x):
        raise ValueError(f"{name} must be a finite number.")
    return x


def _in_range(name, x, lo, hi, unit=""):
    if not (lo <= x <= hi):
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}{unit}, got {x:g}.")
    return x


def validate_inputs(r0, infectious_days, vaccination_pct, isolation_pct,
                    isolation_delay_days, beds, town_type):
    """Check every setting and return a normalised dict.

    Raises ValueError with a message the learner can read.
    """
    r0 = _in_range("R0", _number("R0", r0), 0.5, 6.0)
    infectious_days = _in_range("Infectious period", _number("Infectious period", infectious_days), 1.0, 21.0, " days")
    vaccination_pct = _in_range("Vaccination", _number("Vaccination", vaccination_pct), 0.0, 100.0, " %")
    isolation_pct = _in_range("Isolation share", _number("Isolation share", isolation_pct), 0.0, 100.0, " %")
    isolation_delay_days = _in_range("Isolation delay", _number("Isolation delay", isolation_delay_days), 0.0, 14.0, " days")
    beds_f = _number("Hospital beds", beds)
    if beds_f != int(beds_f):
        raise ValueError("Hospital beds must be a whole number.")
    beds = int(_in_range("Hospital beds", beds_f, 0, 300))
    if town_type not in TOWN_TYPES:
        raise ValueError(f"Town type must be one of {TOWN_TYPES}, got {town_type!r}.")
    return {
        "r0": r0,
        "infectious_days": infectious_days,
        "vaccination_pct": vaccination_pct,
        "isolation_pct": isolation_pct,
        "isolation_delay_days": isolation_delay_days,
        "beds": beds,
        "town_type": town_type,
    }
