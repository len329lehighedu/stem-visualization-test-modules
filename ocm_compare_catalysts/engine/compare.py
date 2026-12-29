"""Side-by-side comparison of two catalysts: validation, statistics and rule-based warnings.

No model is trained here. Everything is a filter and a summary on copies of the cleaned frame.
"""
import numpy as np
import pandas as pd

from .features import OPERATING_FEATURES, CATALYST_FEATURES, TARGETS

MIN_EXPERIMENTS = 5
# Real catalysts all span 700-900 C except a few (lowest Temp IoU 0.75), so 0.8 is
# the level at which real Temp differences are flagged.
OVERLAP_THRESHOLD = 0.8
MAX_MEAN_TEMP_GAP = 50.0
TEMP_COLUMN = "Temp"
YIELD_COLUMN = "C2y"


def catalyst_options(df: pd.DataFrame) -> list:
    """Sorted unique non-empty catalyst names from the Name column."""
    names = df["Name"].dropna().astype(str).str.strip()
    names = names[names != ""]
    return sorted(names.unique().tolist())


def validate_pair(name_a, name_b, names) -> str | None:
    """Return None when the two picks are valid, else a readable message."""
    if not name_a or not name_b:
        return "Choose a catalyst in both pickers to compare."
    if name_a not in names or name_b not in names:
        return "Choose catalysts from the list; one of the names is unknown."
    if name_a == name_b:
        return "Choose two different catalysts; the same one was picked twice."
    return None


def _subset(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Copy of the rows for one catalyst."""
    return df[df["Name"] == name].copy()


def _stats(sub: pd.DataFrame) -> dict:
    """Plain-Python summary of one catalyst's experiments."""
    return {
        "n": int(len(sub)),
        "best_c2": float(sub[YIELD_COLUMN].max()),
        "mean_c2": float(sub[YIELD_COLUMN].mean()),
        "temp_min": float(sub[TEMP_COLUMN].min()),
        "temp_max": float(sub[TEMP_COLUMN].max()),
    }


def compare_pair(df: pd.DataFrame, name_a: str, name_b: str, y: str, x: str) -> dict:
    """Statistics and overlay arrays for two catalysts.

    Works on copies so the shared frame is never changed. Rows with a missing
    value in the chosen x or y column are dropped before plotting, so the
    returned arrays contain no NaN.
    """
    result = {"stats": {}, "overlay": {}}
    for label, name in (("A", name_a), ("B", name_b)):
        sub = _subset(df, name)
        result["stats"][label] = _stats(sub)
        plot_sub = sub[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
        result["overlay"][label] = {
            "name": name,
            "x": [float(v) for v in plot_sub[x].values],
            "y": [float(v) for v in plot_sub[y].values],
        }
    return result


def _interval_iou(lo_a, hi_a, lo_b, hi_b) -> float:
    """Intersection over union of two closed intervals; 0 when they do not overlap."""
    inter = max(0.0, min(hi_a, hi_b) - max(lo_a, lo_b))
    union = max(hi_a, hi_b) - min(lo_a, lo_b)
    if union <= 0:
        return 1.0 if hi_a == hi_b and lo_a == lo_b else 0.0
    return float(inter / union)


def range_warnings(df: pd.DataFrame, name_a: str, name_b: str, x: str,
                   min_experiments: int = MIN_EXPERIMENTS,
                   overlap_threshold: float = OVERLAP_THRESHOLD,
                   max_mean_temp_gap: float = MAX_MEAN_TEMP_GAP) -> list:
    """Warnings about unfair comparisons; an empty list when none apply.

    Checks the x condition and every other numeric operating condition for
    interval overlap (IoU below the threshold), the mean temperature gap, and
    a small number of experiments per catalyst.
    """
    a = _subset(df, name_a)
    b = _subset(df, name_b)
    warnings = []
    conditions = [x] + [c for c in OPERATING_FEATURES + CATALYST_FEATURES
                        if c != x and c in df.columns and c not in TARGETS]
    different = []
    for cond in conditions:
        if cond not in df.columns:
            continue
        iou = _interval_iou(a[cond].min(), a[cond].max(), b[cond].min(), b[cond].max())
        if iou < overlap_threshold:
            different.append(cond)
    if different:
        warnings.append(
            "The two catalysts were tested in different ranges of: "
            + ", ".join(different)
            + ". A higher yield may reflect easier conditions, not a better catalyst.")
    gap = abs(float(a[TEMP_COLUMN].mean()) - float(b[TEMP_COLUMN].mean()))
    if gap > max_mean_temp_gap:
        warnings.append(
            f"Mean temperatures differ by {gap:.0f} K; compare yields with care.")
    for label, sub in (("A", a), ("B", b)):
        if len(sub) < min_experiments:
            warnings.append(
                f"Catalyst {label} has only {len(sub)} experiments (fewer than {min_experiments}).")
    return warnings
