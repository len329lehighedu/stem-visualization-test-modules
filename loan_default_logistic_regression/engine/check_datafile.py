"""Checks on the built-in data frame."""
import numpy as np

EXPECTED_ROWS = 2000
RATE_BAND = (0.09, 0.11)


def check_frame(frame):
    """Raise ValueError with a readable message if the data is unusable."""
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(frame)}.")
    values = frame[["income_k", "debt_ratio", "years_employed"]].to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Built-in data contains NaN or infinite values.")
    rate = float(frame["defaulted"].mean())
    if not RATE_BAND[0] <= rate <= RATE_BAND[1]:
        raise ValueError(f"Default rate {rate:.3f} outside 9-11%.")
    return True
