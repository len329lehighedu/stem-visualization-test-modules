"""Single source of truth for user input validation."""
import math


def validate_beds(value):
    """Return an integer bed count in 1..100 or raise a readable ValueError."""
    if isinstance(value, bool) or value is None:
        raise ValueError("Hospital beds must be a whole number from 1 to 100.")
    if isinstance(value, float):
        if not math.isfinite(value) or value != int(value):
            raise ValueError("Hospital beds must be a whole number from 1 to 100.")
        value = int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text.lstrip("+").isdigit() and not (text.startswith("-") and text[1:].isdigit()):
            raise ValueError("Hospital beds must be a whole number from 1 to 100.")
        value = int(text)
    if not isinstance(value, int):
        raise ValueError("Hospital beds must be a whole number from 1 to 100.")
    if value < 1 or value > 100:
        raise ValueError("Hospital beds must be a whole number from 1 to 100.")
    return value


def validate_seed(value):
    """Return an integer seed in 0..99999 or raise ValueError."""
    if isinstance(value, bool) or value is None:
        raise ValueError("Random seed must be a whole number from 0 to 99999.")
    if isinstance(value, float):
        if not math.isfinite(value) or value != int(value):
            raise ValueError("Random seed must be a whole number from 0 to 99999.")
        value = int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text.isdigit():
            raise ValueError("Random seed must be a whole number from 0 to 99999.")
        value = int(text)
    if not isinstance(value, int) or value < 0 or value > 99999:
        raise ValueError("Random seed must be a whole number from 0 to 99999.")
    return value


def validate_guess(value):
    """Return a non-negative integer guess or raise ValueError."""
    if isinstance(value, bool) or value is None:
        raise ValueError("A guess must be a non-negative whole number.")
    if isinstance(value, str):
        text = value.strip()
        if not text.isdigit():
            raise ValueError("A guess must be a non-negative whole number.")
        return int(text)
    if isinstance(value, float):
        if not math.isfinite(value) or value != int(value) or value < 0:
            raise ValueError("A guess must be a non-negative whole number.")
        return int(value)
    if not isinstance(value, int) or value < 0:
        raise ValueError("A guess must be a non-negative whole number.")
    return value
