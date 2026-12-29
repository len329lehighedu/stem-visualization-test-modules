"""Least-squares line of price against sqft, residuals and leverage helpers."""

import numpy as np
import pandas as pd


def ols_line(df: pd.DataFrame):
    """Slope and intercept of price_usd on sqft using all rows.

    Uses the normal-equation form slope = Sxy/Sxx, intercept = ybar - slope*xbar.
    Returns (slope, intercept, residuals) with residuals = y - (b0 + b1*x).
    """
    x = df["sqft"].to_numpy(dtype=float)
    y = df["price_usd"].to_numpy(dtype=float)
    xbar = x.mean()
    ybar = y.mean()
    sxx = np.sum((x - xbar) ** 2)
    sxy = np.sum((x - xbar) * (y - ybar))
    slope = sxy / sxx
    intercept = ybar - slope * xbar
    residuals = y - (intercept + slope * x)
    return float(slope), float(intercept), residuals


def leverage_weights(df: pd.DataFrame) -> np.ndarray:
    """Approximate leverage (x - xbar)/Sxx per house for the size-only fit."""
    x = df["sqft"].to_numpy(dtype=float)
    xbar = x.mean()
    sxx = np.sum((x - xbar) ** 2)
    return (x - xbar) / sxx


def price_shift_slope_change(df: pd.DataFrame, index: int, delta: float) -> float:
    """Change in the size-only slope when one house price rises by delta."""
    base_slope, _, _ = ols_line(df)
    edited = df.copy()
    edited.loc[edited.index[index], "price_usd"] = edited["price_usd"].iloc[index] + delta
    new_slope, _, _ = ols_line(edited)
    return new_slope - base_slope
