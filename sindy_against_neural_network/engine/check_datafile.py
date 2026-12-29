"""Validation of uploaded CSV trajectories and split settings. Never raises; returns messages."""
import io

import numpy as np
import pandas as pd

from engine.splits import check_split_settings as _check_split

MAX_BYTES = 5 * 1024 * 1024
MIN_ROWS = 100
MAX_STATES = 6
SPACING_TOL = 0.01


def validate_dataframe(df):
    """Check a parsed frame. Returns (DataFrame, None) or (None, message).

    Expects column 't' first, then x1, x2, ... Used by upload parsing and tabs.
    """
    try:
        if df is None or df.shape[0] == 0:
            return None, "The file has no data rows."
        cols = [str(c).strip() for c in df.columns]
        if "t" not in cols:
            return None, "The file has no column named 't'. The first column must be t."
        if cols[0] != "t":
            return None, "The first column must be named 't'."
        states = cols[1:]
        if len(states) < 1:
            return None, "The file needs at least one state column (x1, x2, ...) after t."
        if len(states) > MAX_STATES:
            return None, "At most %d state columns are allowed; found %d." % (MAX_STATES, len(states))
        df = df.copy()
        df.columns = cols
        values = df.apply(pd.to_numeric, errors="coerce")
        if values.isna().any().any():
            return None, "All values must be numeric; found missing or text entries."
        arr = values.to_numpy(dtype=float)
        if not np.all(np.isfinite(arr)):
            return None, "All values must be finite (no NaN or inf)."
        if arr.shape[0] < MIN_ROWS:
            return None, "At least %d rows are required; found %d." % (MIN_ROWS, arr.shape[0])
        t = arr[:, 0]
        dt = np.diff(t)
        if np.any(dt <= 0):
            return None, "Column t must be strictly increasing."
        med = np.median(dt)
        if med <= 0 or np.max(np.abs(dt - med)) / med > SPACING_TOL:
            return None, "Column t must be near-uniformly spaced (max relative deviation <= 1%)."
        return pd.DataFrame(arr, columns=cols), None
    except Exception as exc:  # validator must never raise
        return None, "Could not validate the data: " + str(exc)


def validate_upload(raw):
    """Parse uploaded CSV bytes. Returns (DataFrame or None, message or None). Never raises."""
    try:
        if raw is None or len(raw) == 0:
            return None, "The uploaded file is empty."
        if len(raw) > MAX_BYTES:
            return None, "The file is larger than 5 MB."
        try:
            text = raw.decode("utf-8-sig") if isinstance(raw, (bytes, bytearray)) else str(raw)
        except UnicodeDecodeError:
            return None, "The file is not valid UTF-8 text."
        if not text.strip():
            return None, "The uploaded file is empty."
        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            return None, "Could not parse the CSV (rows may have inconsistent lengths): " + str(exc)
        if df.shape[1] < 2:
            return None, "The file needs at least two columns: t and one state column."
        return validate_dataframe(df)
    except Exception as exc:
        return None, "Could not read the upload: " + str(exc)


def check_split_settings(segment_lengths, split_type, train_fraction, block_length, n_terms):
    """Return (ok, message). Never raises; delegates to engine.splits.check_split_settings."""
    try:
        return _check_split(segment_lengths, split_type, train_fraction, block_length, n_terms)
    except Exception as exc:
        return False, "Could not check the split settings: " + str(exc)
