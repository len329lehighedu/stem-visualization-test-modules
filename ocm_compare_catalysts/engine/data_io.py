"""Load, clean and filter the OCM dataset."""
import numpy as np
import pandas as pd

MIN_ROWS = 50

# Text/identifier columns that are never used as numeric features.
# Support_ID is a numeric support code and is kept.
TEXT_COLUMNS = ["Name", "M1", "M2", "M3", "Support"]


def load_dataset(path):
    """Read the CSV, strip column names and keep numeric columns.

    Returns (frame, dropped_count). Text columns are removed before the
    missing-value filter so that they cannot empty the table. Name is kept
    separately for grouping. Only rows with a missing value in a numeric
    column are dropped.
    """
    raw = pd.read_csv(path)
    raw.columns = [c.strip() for c in raw.columns]
    names = raw["Name"].astype(str).values
    numeric = raw.drop(columns=[c for c in TEXT_COLUMNS if c in raw.columns])
    numeric = numeric.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.select_dtypes(include=[np.number])
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric["Name"] = names
    before = len(numeric)
    cleaned = numeric.dropna().reset_index(drop=True)
    dropped = before - len(cleaned)
    return cleaned, dropped


def check_min_rows(n):
    """Raise ValueError when fewer than MIN_ROWS rows are available."""
    if n < MIN_ROWS:
        raise ValueError(
            f"Only {n} rows available; at least {MIN_ROWS} are needed.")


def filter_explore(frame, ch4_conv_min, temp_min, temp_max):
    """Filter by minimum CH4 conversion and temperature range.

    Raises ValueError when the result is empty.
    """
    mask = (frame["CH4_conv"] >= ch4_conv_min) & \
        (frame["Temp"] >= temp_min) & (frame["Temp"] <= temp_max)
    out = frame[mask]
    if len(out) == 0:
        raise ValueError("No experiments match the current filter.")
    return out
