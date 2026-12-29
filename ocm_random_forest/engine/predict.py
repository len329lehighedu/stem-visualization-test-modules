"""Prediction for the Predict tab: tree-spread band, training range, nearest experiments.

No Bokeh import here, so every function can be tested alone.
"""
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from engine import check_datafile as cd
from engine.forest import fit_forest
from engine.splits import make_split

PREDICT_SEED = 0
DEFAULT_TREES = 100
DEFAULT_DEPTH = 12
NEIGHBOURS = 5
BAND = (5, 95)
RANGE_KEY = "predict_forest"
FOREST_TRAIN_KEY = "run"


def input_columns(full_df):
    """Column names for the Predict controls, read from the data file.

    Returns a dict with 'catalyst' (name column), 'temperature' (Temp) and
    'flows' (every other input column the forest can use, in file order).
    The flows are the numeric input columns of the file that are not the
    catalyst, temperature or the target; outcome columns are excluded because
    they would be leakage.
    """
    numeric = [c for c in cd.numeric_inputs(full_df) if c not in cd.OUTCOME_COLUMNS]
    flows = [c for c in numeric if c not in ("Temp",)]
    return {"catalyst": cd.NAME, "temperature": "Temp", "flows": flows}


def _as_bundle(stored):
    """The forest bundle inside a stored value.

    The Train tab stores a run dict ({'frame', 'split', 'fit', ...}); the Predict
    tab stores the bundle itself (with 'model', 'imputer', 'inputs', 'frame',
    'split'). Both are accepted, and the result always has the bundle keys.
    """
    if stored is None:
        return None
    if "model" in stored and "inputs" in stored:
        return stored
    fit = stored.get("fit")
    if fit is None or "model" not in fit:
        return None
    # The Train tab keeps frame and split next to the fit; a fit that already
    # carries them (the default forest) is used as it is.
    frame = stored.get("frame", fit.get("frame"))
    split = stored.get("split", fit.get("split"))
    if frame is None or split is None:
        raise ValueError("The stored forest has no data split; train the forest again.")
    if fit.get("frame") is frame and fit.get("split") is split:
        return fit
    bundle = dict(fit)
    bundle["frame"] = frame
    bundle["split"] = split
    return bundle


def forest_source(storage, engine):
    """Return (bundle, source_label).

    Uses the Train-tab forest when stored under the run key, otherwise fits the
    default forest once and caches it under its own key so Train-tab runs are
    untouched.
    """
    bundle = _as_bundle(storage.get(FOREST_TRAIN_KEY))
    if bundle is not None:
        return bundle, "Train-tab forest"
    cached = storage.get(RANGE_KEY)
    if cached is not None:
        return cached, "default forest (fitted on the random split)"
    df, _ = engine.data()
    inputs = engine.default_inputs()
    split = make_split(df, "random", 0.2, PREDICT_SEED)
    fit = fit_forest(df, split, inputs, DEFAULT_TREES, DEFAULT_DEPTH, PREDICT_SEED)
    fit["split"] = split
    fit["frame"] = df
    storage[RANGE_KEY] = fit
    return fit, "default forest (fitted on the random split)"


def _train_rows(bundle):
    """Training split rows of a forest bundle (full frame, training indices)."""
    df = bundle["frame"]
    return df.iloc[bundle["split"]["train"]]


def predict_point(forest_bundle, catalyst, values, full_df=None):
    """Predict C2y and the 5-95 percentile band of the trees for one point.

    values: dict column name -> finite float for every input of the forest.
    full_df: all experiments; used for the range when the catalyst is absent from
    the forest's training rows (a Train-tab run may have filtered them out).
    Returns mean, p5, p95, tree_predictions (array), out_of_range (list of
    offending input names), message (text for the status line).
    Raises ValueError with a readable message for missing or non-finite input.
    """
    inputs = forest_bundle["inputs"]
    missing = [c for c in inputs if c not in values]
    if missing:
        raise ValueError(f"Missing input value(s): {missing}")
    row = []
    for c in inputs:
        v = values[c]
        try:
            fv = float(v)
        except (TypeError, ValueError) as err:
            raise ValueError(f"Input '{c}' is not a number: {v!r}") from err
        if not math.isfinite(fv):
            raise ValueError(f"Input '{c}' must be a finite number, got {v!r}")
        row.append(fv)
    x = np.asarray([row], dtype=float)
    x = forest_bundle["imputer"].transform(x)
    model = forest_bundle["model"]
    trees = np.array([t.predict(x)[0] for t in model.estimators_], dtype=float)
    # The mean is taken from the per-tree predictions, not from model.predict:
    # sklearn sums tree outputs over threads (n_jobs=-1) in completion order, which
    # changes the last bit between calls. Averaging the same array is deterministic
    # and equals the forest mean (the average of its trees).
    mean = float(trees.mean())
    p5, p95 = (float(v) for v in np.percentile(trees, BAND))
    out = out_of_range(forest_bundle, catalyst, values, full_df=full_df)
    return {"mean": mean, "p5": p5, "p95": p95, "tree_predictions": trees,
            "out_of_range": out, "message": range_message(out)}


def catalyst_range(train_rows, catalyst, full_df=None, inputs=None):
    """Min and max of each numeric input over the catalyst's training rows.

    Returns {'min': {...}, 'max': {...}, 'no_rows': bool, 'n': int}. When the
    catalyst has no training rows, the range is taken from all rows of the full
    data (if given) and no_rows is True so the tab can say so.
    """
    rows = train_rows[train_rows[cd.NAME].astype(str) == str(catalyst)]
    no_rows = len(rows) == 0
    if no_rows:
        if full_df is None:
            raise ValueError(f"Catalyst '{catalyst}' has no training rows.")
        rows = full_df[full_df[cd.NAME].astype(str) == str(catalyst)]
        if len(rows) == 0:
            raise ValueError(f"Catalyst '{catalyst}' is not in the data.")
    if inputs is None:
        inputs = [c for c in cd.numeric_inputs(rows) if c not in cd.OUTCOME_COLUMNS]
    lo = {c: float(rows[c].min()) for c in inputs}
    hi = {c: float(rows[c].max()) for c in inputs}
    return {"min": lo, "max": hi, "no_rows": bool(no_rows), "n": int(len(rows))}


def out_of_range(forest_bundle, catalyst, values, full_df=None):
    """Names of inputs outside [min, max] of the catalyst's training rows.

    Bounds are inclusive. A catalyst with a single training row has a
    degenerate range, so any different value is flagged. A catalyst with no
    training rows falls back to its rows in full_df (or the bundle's frame).
    """
    fallback = forest_bundle["frame"] if full_df is None else full_df
    rng = catalyst_range(_train_rows(forest_bundle), catalyst,
                         full_df=fallback, inputs=forest_bundle["inputs"])
    flagged = []
    for c in forest_bundle["inputs"]:
        v = float(values[c])
        if v < rng["min"][c] or v > rng["max"][c]:
            flagged.append(c)
    return flagged


def range_message(flagged):
    """Warning text for the status line; empty string when all inputs are inside."""
    if not flagged:
        return ""
    return (f"Outside the training range for this catalyst: {', '.join(flagged)}. "
            "The forest has seen no experiments there; treat the prediction with caution.")


def slider_limits(range_dict, columns):
    """Slider limits: catalyst range extended 10% of its span each side.

    Temperature and flows are clipped at 0 (lower bound). Returns
    {column: (start, end)}.
    """
    out = {}
    for c in columns:
        lo, hi = range_dict["min"][c], range_dict["max"][c]
        span = hi - lo
        start = lo - 0.1 * span
        end = hi + 0.1 * span
        start = max(0.0, start)
        if end <= start:
            end = start + 1.0
        out[c] = (start, end)
    return out


def median_fill(train_rows, catalyst, columns, full_df=None):
    """Training medians of the catalyst for inputs not on the controls.

    Falls back to the catalyst's rows in full_df when it has no training rows.
    """
    rows = train_rows[train_rows[cd.NAME].astype(str) == str(catalyst)]
    if len(rows) == 0 and full_df is not None:
        rows = full_df[full_df[cd.NAME].astype(str) == str(catalyst)]
    if len(rows) == 0:
        raise ValueError(f"Catalyst '{catalyst}' has no rows for median fill.")
    return {c: float(rows[c].median()) for c in columns}


def nearest_experiments(full_df, catalyst, values, scales, k=NEIGHBOURS):
    """The k closest real experiments of the catalyst to the chosen point.

    Each input is divided by scales[c] (training std, 1 if zero) before the
    Euclidean distance is taken. Uses all rows of the catalyst in the full
    data. Returns a DataFrame with the input columns, the measured C2y and the
    distance, sorted ascending.
    """
    rows = full_df[full_df[cd.NAME].astype(str) == str(catalyst)]
    if len(rows) == 0:
        raise ValueError(f"Catalyst '{catalyst}' is not in the data.")
    cols = list(scales)
    z_rows = rows[cols].to_numpy(float) / np.asarray([scales[c] for c in cols], float)
    z_pt = np.asarray([float(values[c]) for c in cols], float) / np.asarray([scales[c] for c in cols], float)
    dist = np.sqrt(((z_rows - z_pt) ** 2).sum(axis=1))
    order = np.argsort(dist, kind="stable")[:min(int(k), len(dist))]
    out = rows.iloc[order][cols + [cd.TARGET]].copy()
    out["distance"] = dist[order]
    return out.reset_index(drop=True)


def scales_for(train_rows, catalyst, columns):
    """Training std per input for the catalyst (1 where the std is zero)."""
    rows = train_rows[train_rows[cd.NAME].astype(str) == str(catalyst)]
    out = {}
    for c in columns:
        sd = float(rows[c].std(ddof=0)) if len(rows) else 0.0
        out[c] = sd if sd > 0 and math.isfinite(sd) else 1.0
    return out
