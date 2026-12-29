"""Upload decoding, numeric-column detection and the data-check report.

Shared by every tab. Raises ValueError with a plain message for bad input.
"""
import csv
import io
from typing import List, Tuple

import numpy as np
import pandas as pd

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MIN_USABLE_ROWS = 3
MIN_COLUMNS = 2
NUMERIC_SHARE = 0.9


def check_upload_size(raw: bytes) -> None:
    """Reject uploads above the size limit."""
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("The file is larger than 5 MB. Please upload a smaller CSV.")


def decode_csv(raw: bytes, name: str) -> Tuple[pd.DataFrame, List[str]]:
    """Decode a UTF-8 CSV with a header row; rename duplicate names with a suffix.

    Returns the frame and a list of notices (renamed columns).
    """
    check_upload_size(raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name} is not UTF-8 text. Save it as a UTF-8 CSV.") from exc
    try:
        df = pd.read_csv(io.StringIO(text), header=0)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"{name} has no readable header row.") from exc
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise ValueError(f"{name} has no data rows under its header.")
    # pandas renames duplicate headers itself ("a.1"), so the names are taken from the raw header row.
    header_names = next(csv.reader(io.StringIO(text)), [])
    notices: List[str] = []
    seen: dict = {}
    new_cols = []
    for col in header_names:
        label = str(col)
        if label in seen:
            seen[label] += 1
            new = f"{label}_{seen[label]}"
            notices.append(f"Duplicate column '{label}' renamed to '{new}'.")
        else:
            seen[label] = 0
            new = label
        new_cols.append(new)
    df.columns = new_cols
    return df, notices


def to_numeric_series(col: pd.Series) -> pd.Series:
    """Parse a column as numbers; infinite values become missing."""
    numeric = pd.to_numeric(col, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan)


def numeric_columns(df: pd.DataFrame) -> List[str]:
    """Columns where at least 90% of non-empty values parse as numbers."""
    out = []
    for col in df.columns:
        series = df[col]
        non_empty = series.dropna()
        if non_empty.empty:
            continue
        parsed = to_numeric_series(non_empty)
        if parsed.notna().mean() >= NUMERIC_SHARE:
            out.append(col)
    return out


def check_report(df: pd.DataFrame, columns: List[str]) -> Tuple[List[Tuple[str, str]], bool, str]:
    """Build the data-check rows for the selected columns.

    Returns (rows as (item, value) pairs, blocked flag, plain blocking message).
    """
    rows: List[Tuple[str, str]] = []
    blocked = False
    message = ""
    values = {c: to_numeric_series(df[c]) for c in columns}
    if len(columns) < MIN_COLUMNS:
        blocked = True
        message = "Select at least 2 numeric columns to run PCA."
    rows.append(("rows in file", str(len(df))))
    rows.append(("selected columns", str(len(columns))))
    if columns:
        frame = pd.DataFrame(values)
        usable = frame.dropna(axis=0, how="any")
        rows.append(("rows usable after dropping missing values", str(len(usable))))
        dropped = len(frame) - len(usable)
        if len(frame) and dropped / len(frame) > 0.30:
            rows.append(("warning", f"{dropped} rows ({dropped / len(frame):.0%}) would be dropped; results may be biased."))
        for c in columns:
            missing = int(values[c].isna().sum())
            if missing:
                rows.append((f"missing in '{c}'", str(missing)))
        constant = [c for c in columns if values[c].dropna().nunique() <= 1]
        if constant:
            rows.append(("constant columns (excluded)", ", ".join(map(str, constant))))
        non_constant = [c for c in columns if c not in constant]
        if len(usable) < MIN_USABLE_ROWS:
            blocked = True
            message = "Too few complete rows: at least 3 rows without missing values are needed."
        elif len(non_constant) < MIN_COLUMNS:
            blocked = True
            message = "At least 2 non-constant selected columns are needed."
        elif len(usable) < 5 * len(columns):
            rows.append(("warning", "Fewer than 5 rows per column; the components may be unstable."))
    return rows, blocked, message
