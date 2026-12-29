"""Loading, validation and filtering of the OCM experiment data."""
import numpy as np
import pandas as pd

from app_paths import DATA_FILE

TARGET = "C2y"
NAME = "Name"
OUTCOME_COLUMNS = ["CH4_conv", "C2y", "C2H6y", "C2H4y", "COy", "CO2y",
                   "C2s", "C2H6s", "C2H4s", "COs", "CO2s"]
LEAKAGE_COLUMNS = ["CH4_conv", "C2s", "C2H6s", "C2H4s", "COs", "CO2s"]
TEXT_COLUMNS = ["Name", "M1", "M2", "M3", "Support"]
CONDITION_COLUMNS = ["Temp", "Total_flow", "Ar_flow", "CH4_flow", "O2_flow",
                     "CT", "CH4/O2"]
REQUIRED = [NAME, TARGET, "Temp", "CH4/O2", "Total_flow"]
MIN_CATALYSTS = 3
MIN_ROWS = 30


def load_data(path=DATA_FILE):
    """Read the CSV, clean it and return (frame, dropped_count).

    The header 'Support ' has a trailing space that is stripped. Non-text
    columns are coerced to numbers, infinities become missing, and rows with a
    missing target are dropped and counted.
    """
    try:
        raw = pd.read_csv(path)
    except FileNotFoundError as err:
        raise ValueError(f"Data file not found: {path}") from err
    raw.columns = [str(c).strip() for c in raw.columns]
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Data file is missing required columns: {missing}")
    df = raw.copy()
    for col in df.columns:
        if col not in TEXT_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df[df[TARGET].notna()].reset_index(drop=True)
    return df, before - len(df)


def outcome_columns(df):
    """Outcome columns present in the frame."""
    return [c for c in OUTCOME_COLUMNS if c in df.columns]


def numeric_inputs(df):
    """All numeric columns that may be selected as inputs (target excluded)."""
    cols = []
    for col in df.columns:
        if col in TEXT_COLUMNS or col == TARGET:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def validate_inputs(df, inputs, include_outcomes):
    """Check the selected inputs and return the cleaned list.

    Raises ValueError with a readable message for an empty selection, an
    unknown column, the target as input, or an outcome column while
    include_outcomes is off.
    """
    if inputs is None:
        inputs = []
    cleaned = []
    for col in inputs:
        if col not in cleaned:
            cleaned.append(col)
    if not cleaned:
        raise ValueError("Select at least one input column.")
    unknown = [c for c in cleaned if c not in df.columns]
    if unknown:
        raise ValueError(f"Unknown input column(s): {unknown}")
    if TARGET in cleaned:
        raise ValueError("C2y is the target and cannot be an input.")
    outcomes = [c for c in cleaned if c in OUTCOME_COLUMNS]
    if outcomes and not include_outcomes:
        raise ValueError(
            f"Outcome column(s) {outcomes} need 'Allow outcome columns as inputs'.")
    return cleaned


def leakage_warning(inputs):
    """Warning text naming outcome columns used as inputs, or empty string."""
    found = [c for c in inputs if c in OUTCOME_COLUMNS]
    if not found:
        return ""
    return (f"Leakage: {found} are outcomes of the same experiment. Their test "
            "score is inflated because the answer is already in the inputs.")


def apply_filters(df, temp_range, supports):
    """Filter by temperature window and support; check size limits.

    temp_range is (min, max) in deg C; supports is a list or None for all.
    """
    lo, hi = temp_range
    out = df[(df["Temp"] >= lo) & (df["Temp"] <= hi)]
    if supports:
        out = out[out["Support"].isin(supports)]
    out = out.reset_index(drop=True)
    if out[NAME].nunique() < MIN_CATALYSTS or len(out) < MIN_ROWS:
        raise ValueError(
            f"After filtering, {len(out)} rows and {out[NAME].nunique()} "
            f"catalysts remain; at least {MIN_ROWS} rows and {MIN_CATALYSTS} "
            "catalysts are needed.")
    return out


def data_summary(df, dropped):
    """Row counts, column list and summary statistics for the explorer."""
    cols = [c for c in CONDITION_COLUMNS + [TARGET] if c in df.columns]
    desc = df[cols].describe().T[["count", "min", "max", "mean", "std"]]
    return {
        "rows_read": int(len(df) + dropped),
        "rows_dropped": int(dropped),
        "rows_shown": int(len(df)),
        "columns": list(df.columns),
        "describe": desc,
    }
