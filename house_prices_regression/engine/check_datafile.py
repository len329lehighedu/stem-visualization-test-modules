"""Validation of uploaded house CSV data."""

import io

import numpy as np
import pandas as pd

from engine.data import COLUMNS

MAX_BYTES = 5 * 1024 * 1024
MIN_ROWS = 20
MAX_ROWS = 5000


def check_upload_size(raw: bytes) -> None:
    """Raise ValueError if the upload is larger than 5 MB."""
    if len(raw) > MAX_BYTES:
        raise ValueError("File is larger than 5 MB; upload a smaller file.")


def parse_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Parse raw CSV bytes into a DataFrame, checking size first."""
    check_upload_size(raw)
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # pandas raises several parser error types
        raise ValueError(f"Could not read the CSV file: {exc}") from exc
    return validate_dataframe(df)


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the houses table and return it with float64 columns.

    Checks exact header order, numeric finite values, row count and positive
    price. Raises ValueError with a readable message on the first problem.
    """
    if list(df.columns) != COLUMNS:
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing column(s): {', '.join(missing)}.")
        raise ValueError("Columns must be in this order: " + ", ".join(COLUMNS) + ".")
    if len(df) < MIN_ROWS:
        raise ValueError(f"At least {MIN_ROWS} data rows are required (got {len(df)}).")
    if len(df) > MAX_ROWS:
        raise ValueError(f"At most {MAX_ROWS} data rows are allowed (got {len(df)}).")
    out = {}
    for col in COLUMNS:
        series = df[col]
        if series.isna().any():
            raise ValueError(f"Column '{col}' has blank or missing values.")
        try:
            values = pd.to_numeric(series, errors="raise").astype("float64")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Column '{col}' must contain only numbers.") from exc
        arr = values.to_numpy()
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Column '{col}' contains infinite or non-finite values.")
        out[col] = arr
    if np.any(out["price_usd"] <= 0):
        raise ValueError("price_usd must be greater than 0 for every house.")
    return pd.DataFrame(out, columns=COLUMNS)
