"""Parsing and validation of typed lists, plus preset generation."""

import math
import re

import numpy as np

MAX_LEN = 12
MIN_LEN = 1
MAX_ABS = 1_000_000
PRESETS = ("random", "already sorted", "reversed", "many duplicates")

_TOKEN = re.compile(r"^-?\d+$")


def parse_list(text: str) -> list[int]:
    """Parse whole numbers separated by commas or whitespace.

    Raises ValueError with a learner-readable message on any invalid input.
    """
    if text is None or not str(text).strip():
        raise ValueError("Please type between 1 and 12 whole numbers, for example: 5, 2, 9, 1.")
    tokens = [t for t in re.split(r"[,\s]+", str(text).strip()) if t]
    values = []
    for tok in tokens:
        if not _TOKEN.match(tok):
            raise ValueError(
                f"'{tok}' is not a whole number. Use only digits, with an optional minus sign.")
        value = int(tok)
        if abs(value) > MAX_ABS:
            raise ValueError(f"{value} is too large; each value must have absolute value at most 1,000,000.")
        values.append(value)
    if len(values) < MIN_LEN:
        raise ValueError("Please type at least one number.")
    if len(values) > MAX_LEN:
        raise ValueError(f"You typed {len(values)} numbers; the limit for stepping is 12.")
    return values


def make_preset(name: str, length: int, seed: int) -> list[int]:
    """Return an integer list for a preset name, length 8 to 12, from a fixed seed."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'.")
    length = int(length)
    if not 8 <= length <= 12:
        raise ValueError("Preset length must be between 8 and 12.")
    rng = np.random.default_rng(seed)
    if name == "random":
        return [int(x) for x in rng.integers(-50, 51, size=length)]
    if name == "already sorted":
        return sorted(int(x) for x in rng.integers(-50, 51, size=length))
    if name == "reversed":
        return sorted((int(x) for x in rng.integers(-50, 51, size=length)), reverse=True)
    pool = rng.integers(-5, 6, size=3)
    return [int(x) for x in rng.choice(pool, size=length)]
