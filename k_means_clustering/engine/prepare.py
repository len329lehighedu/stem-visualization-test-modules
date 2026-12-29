"""Missing-value handling, sampling and standardization."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_ROWS = 5000
SAMPLE_SEED = 0
STRATEGIES = ("drop", "mean", "median")


@dataclass
class Prepared:
    """Cleaned two-column data ready for clustering."""
    X: np.ndarray
    row_ids: np.ndarray
    sampled: bool
    means: np.ndarray
    sds: np.ndarray
    rows_affected: int
    standardized: bool


def _two_columns(frame: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    if x_col == y_col:
        raise ValueError("X and Y must be two different columns.")
    sub = frame[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").astype(float)
    return sub.replace([np.inf, -np.inf], np.nan)


def missing_options(frame: pd.DataFrame, x_col: str, y_col: str) -> dict:
    """Rows affected by each missing-value strategy on the chosen columns."""
    sub = _two_columns(frame, x_col, y_col)
    affected = int(sub.isna().any(axis=1).sum())
    return {"drop": affected, "mean": affected, "median": affected}


def clean(frame: pd.DataFrame, x_col: str, y_col: str, strategy: str, standardize: bool) -> Prepared:
    """Apply missing-value handling, sampling and optional standardization.

    Means and SDs are computed on the rows used for fitting and returned so that
    predict can reuse them unchanged.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown missing-value strategy: {strategy}")
    sub = _two_columns(frame, x_col, y_col)
    affected = int(sub.isna().any(axis=1).sum())
    if sub[x_col].notna().sum() == 0 or sub[y_col].notna().sum() == 0:
        raise ValueError("A chosen column has no usable values.")
    if strategy == "drop":
        sub = sub.dropna()
    elif strategy == "mean":
        sub = sub.fillna(sub.mean())
    else:
        sub = sub.fillna(sub.median())
    row_ids = np.arange(len(frame))[sub.index.to_numpy()] if len(sub) else np.array([], dtype=int)
    sampled = False
    if len(sub) > MAX_ROWS:
        rng = np.random.default_rng(SAMPLE_SEED)
        pick = np.sort(rng.choice(len(sub), size=MAX_ROWS, replace=False))
        sub = sub.iloc[pick]
        row_ids = row_ids[pick]
        sampled = True
    X = sub.to_numpy(dtype=float)
    if X.shape[0] == 0:
        raise ValueError("No rows remain after missing-value handling.")
    means = X.mean(axis=0)
    sds = X.std(axis=0)  # population SD
    if standardize:
        sds_safe = np.where(sds > 0, sds, 1.0)  # constant column keeps SD=1
        X = (X - means) / sds_safe
    else:
        sds_safe = np.ones(2)
    return Prepared(X=X, row_ids=row_ids, sampled=sampled, means=means,
                    sds=sds_safe, rows_affected=affected, standardized=standardize)


def standardize_with(points: np.ndarray, means: np.ndarray, sds: np.ndarray) -> np.ndarray:
    """Apply stored standardization parameters to new points."""
    return (points - means) / sds
