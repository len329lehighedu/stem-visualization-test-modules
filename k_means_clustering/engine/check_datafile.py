"""Upload validation and column classification."""
import csv
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
NUMERIC_THRESHOLD = 0.90
MAX_TEXT_LEVELS = 12


@dataclass
class DataCheck:
    """Result of validating an uploaded CSV."""
    frame: pd.DataFrame
    columns: dict = field(default_factory=dict)
    numeric_columns: list = field(default_factory=list)
    text_columns: list = field(default_factory=list)


def check_upload_size(raw_bytes: bytes) -> None:
    """Raise ValueError if the upload exceeds 5 MB."""
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("File is larger than 5 MB; please upload a smaller CSV.")


def _check_header(raw_bytes: bytes) -> None:
    """Reject empty or duplicate header names before pandas renames them.

    pandas silently renames a duplicate "a" to "a.1", so the check must read the
    raw header row instead of the parsed frame.
    """
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("The file must be UTF-8 encoded text.") from exc
    header = next(csv.reader(io.StringIO(text)), [])
    names = [h.strip() for h in header]
    if not names or any(n == "" for n in names):
        raise ValueError("Every column needs a non-empty name in the header row.")
    if len(set(names)) != len(names):
        raise ValueError("Column names must be unique.")


def _parse(raw_bytes: bytes) -> pd.DataFrame:
    _check_header(raw_bytes)
    try:
        frame = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8")
    except Exception as exc:  # pandas raises several parser error types
        raise ValueError(f"Could not read the file as a UTF-8 comma-separated CSV: {exc}") from exc
    names = [str(c).strip() for c in frame.columns]
    frame.columns = names
    if frame.shape[0] == 0:
        raise ValueError("The file has a header but no data rows.")
    return frame


def _numeric_series(series: pd.Series) -> pd.Series:
    """Coerce to float; unparsable entries become NaN."""
    return pd.to_numeric(series, errors="coerce").astype(float)


def classify_columns(frame: pd.DataFrame) -> dict:
    """Classify each column as numeric, text or all_missing.

    A column is numeric when pandas to_numeric succeeds on at least 90% of its
    non-empty values; stray unparsable entries become missing.
    """
    result = {}
    for name in frame.columns:
        raw = frame[name]
        non_empty = raw.dropna()
        non_empty = non_empty[non_empty.astype(str).str.strip() != ""]
        numeric = _numeric_series(raw)
        if len(non_empty) == 0:
            kind = "all_missing"
            missing = int(len(raw))
            levels = 0
        else:
            ok_fraction = numeric.loc[non_empty.index].notna().mean()
            if ok_fraction >= NUMERIC_THRESHOLD:
                kind = "numeric"
                missing = int(numeric.isna().sum())
                levels = 0
            else:
                kind = "text"
                missing = int(raw.isna().sum())
                levels = int(non_empty.astype(str).nunique())
            if kind == "numeric" and numeric.notna().sum() == 0:
                kind = "all_missing"
        result[name] = {
            "type": kind,
            "missing_count": missing,
            "text_levels": levels,
            "suitable_as_color": kind == "text" and levels <= MAX_TEXT_LEVELS,
        }
    return result


def validate_dataframe(raw_bytes: bytes) -> DataCheck:
    """Validate an uploaded CSV and classify its columns.

    Raises ValueError with a readable message on any invalid input.
    """
    check_upload_size(raw_bytes)
    frame = _parse(raw_bytes)
    columns = classify_columns(frame)
    numeric = [c for c, v in columns.items() if v["type"] == "numeric"]
    text = [c for c, v in columns.items() if v["type"] == "text"]
    if len(numeric) < 2:
        raise ValueError("At least two numeric columns are needed to cluster.")
    for name in numeric:
        frame[name] = _numeric_series(frame[name])
    return DataCheck(frame=frame, columns=columns, numeric_columns=numeric, text_columns=text)
