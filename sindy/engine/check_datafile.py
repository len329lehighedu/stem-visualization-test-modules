"""Validation of uploaded CSV files. All checks raise ValueError with a readable message."""
import io

import numpy as np
import pandas as pd

MAX_BYTES = 5 * 1024 * 1024
MIN_ROWS = 100
MAX_ROWS = 20000
MAX_STATES = 4
MAX_STEP_DEVIATION = 1e-3


def check_upload_size(file_bytes):
    """Reject files larger than 5 MB."""
    if len(file_bytes) > MAX_BYTES:
        raise ValueError("File is larger than 5 MB.")


def validate_dataframe(df):
    """Check header, time column, numeric values, sampling and size.

    Returns (t, states, column_names) with t the first column as float array.
    """
    if df.shape[1] < 2:
        raise ValueError("The file needs a time column and at least one state column.")
    if df.shape[1] - 1 > MAX_STATES:
        raise ValueError(f"At most {MAX_STATES} state columns are allowed.")
    time_name = str(df.columns[0]).strip().lower()
    if time_name not in ("t", "time"):
        raise ValueError("The first column must be the time column named 't' or 'time'.")
    for col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            raise ValueError(f"Column '{col}' contains non-numeric or missing values.")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Column '{col}' contains infinite values.")
    n = len(df)
    if n < MIN_ROWS:
        raise ValueError(f"At least {MIN_ROWS} rows are needed; the file has {n}.")
    if n > MAX_ROWS:
        raise ValueError(f"At most {MAX_ROWS} rows are allowed; the file has {n}.")
    t = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    steps = np.diff(t)
    if np.any(steps <= 0):
        raise ValueError("Time must be strictly increasing.")
    mean_step = steps.mean()
    if np.max(np.abs(steps - mean_step)) / mean_step > MAX_STEP_DEVIATION:
        raise ValueError("Time sampling is irregular; the relative step deviation exceeds 1e-3.")
    states = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return t, states, [str(c) for c in df.columns[1:]]


def parse_csv(file_bytes):
    """Parse raw CSV bytes into (t, states, column_names) after all checks."""
    check_upload_size(file_bytes)
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:  # pandas raises a variety of parse errors
        raise ValueError(f"The file could not be read as CSV: {exc}") from exc
    if df.empty:
        raise ValueError("The file is empty.")
    return validate_dataframe(df)


def check_pool(trajectories):
    """Several uploaded files must share column names and order to be pooled."""
    names = [tuple(tr["names"]) for tr in trajectories]
    if len(set(names)) > 1:
        raise ValueError("All files must have identical state column names and order.")
    return names[0] if names else ()


def check_test_columns(names, expected):
    """A test file must have exactly the training column names and order."""
    if tuple(names) != tuple(expected):
        raise ValueError(f"Test file columns {list(names)} do not match training columns {list(expected)}.")
