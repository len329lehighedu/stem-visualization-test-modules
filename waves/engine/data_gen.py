"""Seeded generator of simulated wave datasets (t, x, y1, y2, y_sum).

The generator is a thin, validated wrapper around Engine.generate so that the
train and test actions use the same rules. The seed is recorded with each run
so results can be reproduced.
"""

from __future__ import annotations

from engine.check_input import SLIDER_RANGES, validate_slider
from engine.wave import Engine

DATA_COLUMNS = ["t", "x", "y1", "y2", "y_sum"]
REQUIRED_SETTINGS = ("amplitude", "wavelength", "frequency")


def check_seed(seed) -> int:
    """Return the seed as a non-negative int or raise ValueError."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    if seed < 0:
        raise ValueError("seed must be zero or positive.")
    return seed


def check_settings(settings: dict) -> dict:
    """Validate the settings needed to generate a dataset and return a copy."""
    if not isinstance(settings, dict):
        raise ValueError("settings must be a dictionary.")
    checked = {}
    for name in REQUIRED_SETTINGS:
        if name not in settings:
            raise ValueError(f"missing setting: {name}")
        ok, msg = validate_slider(name, settings[name])
        if not ok:
            raise ValueError(msg)
        checked[name] = float(settings[name])
    for name in ("amplitude2", "wavelength2", "frequency2"):
        if name in settings:
            ok, msg = validate_slider(name, settings[name])
            if not ok:
                raise ValueError(msg)
            checked[name] = float(settings[name])
    return checked


def generate_dataset(seed: int, settings: dict) -> list:
    """Return rows (t, x, y1, y2, y_sum) for a seeded run.

    Raises ValueError with a readable message for invalid seed or settings.
    """
    seed = check_seed(seed)
    checked = check_settings(settings)
    rows = Engine().generate(seed, checked)
    for row in rows[:1]:
        for column in DATA_COLUMNS:
            if column not in row:
                raise ValueError(f"generator output lacks column {column}")
    return rows


def default_settings() -> dict:
    """Return the slider defaults used by the demo dataset."""
    return {"amplitude": 1.0, "wavelength": 2.0, "frequency": 0.5,
            "amplitude2": 0.7, "wavelength2": 2.0, "frequency2": 0.5}


__all__ = ["DATA_COLUMNS", "SLIDER_RANGES", "check_seed", "check_settings",
           "generate_dataset", "default_settings"]
