"""Validation of slider values and optional uploaded CSV files."""

from __future__ import annotations

import math
import os

import pandas as pd

SLIDER_RANGES = {
    "amplitude": (0.1, 2.0),
    "amplitude2": (0.0, 2.0),
    "wavelength": (0.5, 5.0),
    "wavelength2": (0.5, 5.0),
    "frequency": (0.1, 3.0),
    "frequency2": (0.1, 3.0),
    "phase2": (0.0, 360.0),
    "marked_x": (0.0, 5.0),
}

MAX_CSV_BYTES = 5 * 1024 * 1024
MIN_CSV_ROWS = 10
CSV_COLUMNS = ["t", "y1"]


def validate_slider(name: str, value) -> tuple:
    """Return (ok, message) for a slider value against its stated range."""
    if name not in SLIDER_RANGES:
        return False, f"Unknown setting '{name}'."
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False, f"{name} must be a number."
    if not math.isfinite(number):
        return False, f"{name} must be a finite number."
    low, high = SLIDER_RANGES[name]
    if number < low or number > high:
        return False, f"{name} must be between {low} and {high}."
    return True, ""


def validate_csv(path: str) -> pd.DataFrame:
    """Validate an uploaded CSV with columns t,y1; raise ValueError if invalid."""
    if os.path.getsize(path) > MAX_CSV_BYTES:
        raise ValueError("The file is larger than 5 MB.")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Could not read the file as CSV: {exc}") from exc
    if list(df.columns) != CSV_COLUMNS:
        raise ValueError("Columns must be exactly t,y1 in that order.")
    if len(df) < MIN_CSV_ROWS:
        raise ValueError(f"At least {MIN_CSV_ROWS} rows are required.")
    for col in CSV_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column {col} must be numeric.")
        if not df[col].map(lambda v: math.isfinite(float(v))).all():
            raise ValueError(f"Column {col} contains NaN or inf.")
    if not df["t"].diff().dropna().gt(0).all():
        raise ValueError("Column t must be strictly increasing.")
    return df
