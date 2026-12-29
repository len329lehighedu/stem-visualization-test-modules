"""Design matrix construction: feature selection, duplicate column, polynomial and standardization."""

import numpy as np
import pandas as pd

from engine.data import ALL_FEATURES

SQM_PER_SQFT = 0.092903


def add_sqm_column(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Return a copy with sqm = sqft*0.092903 + N(0, 0.5) noise (fixed seed)."""
    rng = np.random.default_rng(seed + 1000)
    out = df.copy()
    out["sqm"] = out["sqft"].to_numpy() * SQM_PER_SQFT + rng.normal(0.0, 0.5, len(df))
    return out


def feature_names(selected: list[str], poly_degree: int, add_duplicate: bool) -> list[str]:
    """Column names of the design matrix in order."""
    names = []
    for f in selected:
        if f == "sqft" and poly_degree > 1:
            names.extend([f"sqft^{k}" for k in range(1, poly_degree + 1)])
        else:
            names.append(f)
    if add_duplicate:
        names.append("sqm")
    return names


def build_design(df: pd.DataFrame, features: list[str], poly_degree: int,
                 add_duplicate: bool, standardize: bool, train_mask: np.ndarray,
                 seed: int = 0):
    """Build the standardized design matrix.

    Statistics (mean, sd) come from the training rows only. Polynomial terms
    are powers of centered, scaled size (so degree 10 stays well conditioned).
    With standardize=False the real-feature columns are left unscaled (they
    are only centered on the training split), so the penalty acts on raw units.
    Returns (X_std, y, stats) where stats holds mean, sd and the column names.
    """
    if not features:
        raise ValueError("At least one feature must be selected.")
    if poly_degree < 1 or poly_degree > 10:
        raise ValueError("Polynomial degree must be between 1 and 10.")
    work = add_sqm_column(df, seed) if add_duplicate else df
    cols = []
    base_names = []
    for f in features:
        if f == "sqft" and poly_degree > 1:
            raw = work["sqft"].to_numpy()
            mu_s = raw[train_mask].mean()
            sd_s = raw[train_mask].std(ddof=0)
            if sd_s <= 0:
                sd_s = 1.0
            z = (raw - mu_s) / sd_s
            for k in range(1, poly_degree + 1):
                cols.append(z ** k)
                base_names.append(f"sqft^{k}")
        else:
            cols.append(work[f].to_numpy().astype(float))
            base_names.append(f)
    if add_duplicate:
        cols.append(work["sqm"].to_numpy().astype(float))
        base_names.append("sqm")
    X = np.column_stack(cols)
    train = np.asarray(train_mask, dtype=bool)
    mean = X[train].mean(axis=0)
    sd = X[train].std(axis=0, ddof=0)
    sd = np.where(sd <= 0, 1.0, sd)
    Xc = X - mean
    if standardize:
        Xs = Xc / sd
    else:
        # Keep the real-feature scale; polynomial columns stay scaled (their
        # conditioning is the reason they are built from z) and the duplicate
        # keeps its raw scale.
        scale = np.ones(X.shape[1])
        Xs = Xc / scale
    y = work["price_usd"].to_numpy().astype(float)
    stats = {"mean": mean, "sd": sd if standardize else np.ones(X.shape[1]),
             "names": base_names, "y_mean": float(y[train].mean())}
    return Xs, y, stats
