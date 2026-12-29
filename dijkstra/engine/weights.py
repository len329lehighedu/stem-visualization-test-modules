"""Validation of edited edge weights and node pairs."""

import math

MIN_WEIGHT = 0
MAX_WEIGHT = 99


def parse_weight(text) -> int:
    """Parse one weight from edge-table text.

    Accepts an integer from 0 to 99. Rejects empty, non-numeric, negative,
    fractional, infinite and out-of-range values.

    Raises:
        ValueError: With a readable message.
    """
    if text is None or str(text).strip() == "":
        raise ValueError("The weight is empty. Enter an integer from 0 to 99.")
    raw = str(text).strip()
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"'{raw}' is not a number. Enter an integer from 0 to 99.")
    if math.isinf(value) or math.isnan(value):
        raise ValueError("The weight must be a finite integer from 0 to 99.")
    if value != int(value):
        raise ValueError(f"'{raw}' is not a whole number. Enter an integer from 0 to 99.")
    value = int(value)
    if value < MIN_WEIGHT:
        raise ValueError(f"{value} is negative. Weights must be from 0 to 99.")
    if value > MAX_WEIGHT:
        raise ValueError(f"{value} is above 99. Weights must be from 0 to 99.")
    return value


def check_pair(start, end) -> None:
    """Raise ValueError if start and end are the same node."""
    if start == end:
        raise ValueError("Start and end must be different nodes.")
