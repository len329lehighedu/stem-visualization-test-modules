"""Scores, error tables, permutation importance and display sampling."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from engine.check_datafile import NAME, TARGET

DISPLAY_CAP = 5000


def score_splits(predictions, targets):
    """R2, RMSE and MAE per split. R2 is None when the target is constant."""
    out = {}
    for name in predictions:
        y, p = np.asarray(targets[name], float), np.asarray(predictions[name], float)
        if len(y) == 0:
            raise ValueError(f"Split '{name}' is empty.")
        const = np.ptp(y) == 0
        out[name] = {
            "r2": None if const else float(r2_score(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mae": float(mean_absolute_error(y, p)),
            "n": int(len(y)),
        }
    return out


def temperature_band(temp):
    """Lower edge of the 50 K band containing temp."""
    return np.floor(np.asarray(temp, float) / 50.0) * 50.0


def error_tables(df, split, predictions, group):
    """Per-group n, MAE and bias (predicted minus measured) on the test split.

    group is 'catalyst' (Name) or 'temperature' (50 K bands).
    """
    te = split["test"]
    y = df[TARGET].to_numpy(float)[te]
    p = np.asarray(predictions["test"], float)
    if group == "catalyst":
        keys = df[NAME].astype(str).to_numpy()[te]
    elif group == "temperature":
        keys = temperature_band(df["Temp"].to_numpy(float)[te])
    else:
        raise ValueError(f"Unknown group: {group}")
    frame = pd.DataFrame({"group": keys, "err": p - y, "abs": np.abs(p - y)})
    table = frame.groupby("group").agg(n=("err", "size"),
                                      mae=("abs", "mean"),
                                      bias=("err", "mean")).reset_index()
    return table


def permutation_importances(model, X_val, y_val, seed):
    """Mean permutation importance on the validation split, 5 repeats."""
    res = permutation_importance(model, X_val, y_val, n_repeats=5,
                                 random_state=int(seed), n_jobs=-1)
    return np.asarray(res.importances_mean, float)


def plot_sample(n_rows, seed, cap=DISPLAY_CAP):
    """Sorted seeded row indices for display: all rows up to cap, else exactly cap."""
    n_rows = int(n_rows)
    if n_rows <= cap:
        return np.arange(n_rows)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n_rows, size=cap, replace=False))
