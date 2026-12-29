"""Human-readable text for the tabs. No Bokeh imports."""
from typing import List, Optional, Sequence, Tuple

import numpy as np

EQUAL_VARIANCE_TOLERANCE = 0.05


def columns_used_text(columns: Sequence[str]) -> str:
    """The sentence that shows which columns entered the analysis."""
    if not columns:
        return "No columns entered the analysis yet."
    return "Columns in the analysis: " + ", ".join(columns) + "."


def dropped_rows_text(dropped: int, total: int) -> Optional[str]:
    """Notice about listwise deletion, or None when nothing was dropped."""
    if dropped <= 0:
        return None
    return f"{dropped} of {total} rows were dropped because a selected column was missing."


def subsample_text(used: int, total: int) -> str:
    """Notice that rows were subsampled to the maximum."""
    return f"Only {used} of {total} rows were used (a fixed random sample with seed 0)."


def equal_variance_note(eigenvalues: Sequence[float]) -> Optional[str]:
    """Warn when two neighbouring eigenvalues are within 5% of each other."""
    eig = np.asarray(eigenvalues, dtype=float)
    for i in range(len(eig) - 1):
        a, b = eig[i], eig[i + 1]
        if a > 0 and abs(a - b) / a <= EQUAL_VARIANCE_TOLERANCE:
            return (f"Components {i + 1} and {i + 2} have nearly equal variance, "
                    "so their individual directions are not stable.")
    return None


def report_rows_text(rows: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Return the check rows unchanged; kept as the single formatting point."""
    return list(rows)
