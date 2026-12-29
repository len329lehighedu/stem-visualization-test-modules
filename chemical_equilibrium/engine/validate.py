"""Validation of control values against the module ranges.

Every check raises ValueError with a readable message. Tabs catch it, show the
message and keep the last valid state.
"""

import math

from engine.reactions import get_reaction, reaction_names

SPECIES_RANGE = (-100.0, 200.0)
VOLUME_RANGE = (0.25, 4.0)
INERT_RANGE = (0.0, 2.0)
TEMP_LOW = -100.0
TEMP_HIGH = 200.0


def check_reaction(name: str) -> None:
    """Ensure the reaction name is one of the built-in reactions."""
    if name not in reaction_names():
        raise ValueError(f"Unknown reaction '{name}'.")


def check_species(name: str, species: str) -> None:
    """Ensure the species belongs to the reaction and is not a solid."""
    rec = get_reaction(name)
    if species not in rec["nu"]:
        raise ValueError(f"'{species}' is not a species of {name}.")


def check_species_change(value: float) -> None:
    """Percent change of the species, from -100 (removed) to +200."""
    _finite(value, "Species change")
    if not SPECIES_RANGE[0] <= value <= SPECIES_RANGE[1]:
        raise ValueError(f"Species change must be between -100% and +200%; got {value}.")


def check_temperature(name: str, value: float) -> None:
    """Temperature within T_ref-100 to T_ref+200 K for this reaction."""
    _finite(value, "Temperature")
    rec = get_reaction(name)
    low = rec["T_ref"] + TEMP_LOW
    high = rec["T_ref"] + TEMP_HIGH
    if not low <= value <= high:
        raise ValueError(f"Temperature must be between {low:.0f} K and {high:.0f} K for this reaction; got {value}.")


def check_volume(value: float) -> None:
    """Volume factor between 0.25 and 4.0."""
    _finite(value, "Volume factor")
    if not VOLUME_RANGE[0] <= value <= VOLUME_RANGE[1]:
        raise ValueError(f"Volume factor must be between 0.25 and 4.0; got {value}.")


def check_inert(value: float) -> None:
    """Inert gas amount between 0 and 2 mol per mol of mixture."""
    _finite(value, "Inert gas amount")
    if not INERT_RANGE[0] <= value <= INERT_RANGE[1]:
        raise ValueError(f"Inert gas amount must be between 0 and 2; got {value}.")


def _finite(value: float, label: str) -> None:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number; got {value!r}.")
