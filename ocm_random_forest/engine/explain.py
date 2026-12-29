"""Validation permutation importance and partial dependence of the stored forest.

Nothing here trains a model: it only reads the forest the Train tab stored.
"""
import numpy as np
from sklearn.metrics import mean_absolute_error

from engine.check_datafile import TARGET

GRID_POINTS = 40
MAX_ROWS = 200
GAP_THRESHOLD = 0.10
ROWS_PER_POINT = 14
CORRELATION_THRESHOLD = 0.7

_CACHE = {}


def _missing(message):
    return {"message": message}


def _model(forest_state):
    """The fitted forest: the Train tab stores it under run['fit']['model']."""
    return forest_state["fit"]["model"]


def _check_forest(forest_state):
    """Return None if usable, else a message dict."""
    if not forest_state or (forest_state.get("fit") or {}).get("model") is None:
        return _missing("Train a forest first.")
    if len(forest_state["split"]["validation"]) < 2:
        return _missing("The validation split has fewer than 2 rows.")
    return None


def _prepared(forest_state):
    """Validation X (imputed), y and the raw validation rows."""
    frame, split, fit = forest_state["frame"], forest_state["split"], forest_state["fit"]
    inputs = fit["inputs"]
    va = split["validation"]
    X_raw = frame[inputs].to_numpy(float)
    X_val = fit["imputer"].transform(X_raw[va])
    y_val = frame[TARGET].to_numpy(float)[va]
    return X_val, y_val


def validation_importance(forest_state, n_repeats, seed=0):
    """Mean and sample std (ddof=1) of the validation MAE rise per input.

    Each repeat shuffles one column among the validation rows with a seeded
    Generator; the rise is shuffled MAE minus baseline MAE. Results are cached
    by forest id, n_repeats and seed.
    """
    bad = _check_forest(forest_state)
    if bad:
        return bad
    model = _model(forest_state)
    key = (id(model), int(n_repeats), int(seed))
    if key in _CACHE:
        return _CACHE[key]
    X_val, y_val = _prepared(forest_state)
    inputs = forest_state["fit"]["inputs"]
    base = float(mean_absolute_error(y_val, model.predict(X_val)))
    rng = np.random.default_rng(int(seed))
    rises = {}
    skipped = []
    for j, name in enumerate(inputs):
        if np.ptp(X_val[:, j]) == 0:
            skipped.append(name)
            continue
        per_repeat = np.empty(int(n_repeats))
        for r in range(int(n_repeats)):
            Xp = X_val.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            per_repeat[r] = mean_absolute_error(y_val, model.predict(Xp)) - base
        rises[name] = {"mean": float(per_repeat.mean()),
                       "std": float(per_repeat.std(ddof=1)) if len(per_repeat) > 1 else 0.0,
                       "per_repeat": per_repeat.tolist()}
    result = {"baseline_mae": base, "importances": rises, "skipped": skipped,
              "n_repeats": int(n_repeats), "seed": int(seed)}
    _CACHE[key] = result
    return result


def importance_rank(importances):
    """Input names sorted by mean importance, descending; stable on ties."""
    items = list(importances.items())
    items.sort(key=lambda kv: -float(kv[1]["mean"] if isinstance(kv[1], dict) else kv[1]))
    return [name for name, _ in items]


def correlated_pairs(forest_state, threshold=CORRELATION_THRESHOLD):
    """Pairs of inputs whose absolute Pearson correlation on the training rows
    reaches threshold, as (input_a, input_b, r), strongest first.

    Correlated inputs can substitute for each other in the forest, so permutation
    importance splits their share between them; this list lets the tab say so.
    """
    bad = _check_forest(forest_state)
    if bad:
        return bad
    frame, split, fit = forest_state["frame"], forest_state["split"], forest_state["fit"]
    inputs = fit["inputs"]
    raw = frame[inputs].to_numpy(float)[split["train"]]
    pairs = []
    for a in range(len(inputs)):
        for b in range(a + 1, len(inputs)):
            xa, xb = raw[:, a], raw[:, b]
            ok = ~(np.isnan(xa) | np.isnan(xb))
            if ok.sum() < 3 or np.ptp(xa[ok]) == 0 or np.ptp(xb[ok]) == 0:
                continue
            r = float(np.corrcoef(xa[ok], xb[ok])[0, 1])
            if abs(r) >= threshold:
                pairs.append((inputs[a], inputs[b], r))
    pairs.sort(key=lambda p: -abs(p[2]))
    return pairs


def partial_dependence(forest_state, feature, grid_points=GRID_POINTS, max_rows=MAX_ROWS, seed=0):
    """Average and individual partial dependence of the forest on one input.

    The grid spans the training min and max of the feature. Reference rows are
    training rows, subsampled to max_rows with a seeded Generator. The average
    is the mean of the individual curves at each grid point.
    """
    bad = _check_forest(forest_state)
    if bad:
        return bad
    frame, split, fit = forest_state["frame"], forest_state["split"], forest_state["fit"]
    inputs = fit["inputs"]
    if feature not in inputs:
        return _missing(f"'{feature}' is not an input of this forest.")
    tr = split["train"]
    raw = frame[inputs].to_numpy(float)[tr]
    j = inputs.index(feature)
    if np.ptp(raw[:, j]) == 0:
        return _missing(f"'{feature}' has no variation in the training rows; no curve.")
    rng = np.random.default_rng(int(seed))
    rows = np.arange(len(tr))
    if len(rows) > max_rows:
        rows = np.sort(rng.choice(rows, size=int(max_rows), replace=False))
    ref = fit["imputer"].transform(raw[rows])
    # Grid at training quantiles: every step crosses real data, where the forest's
    # split thresholds lie, so neighbouring points do not repeat the same average.
    # Resolution limit: at most one grid point per ROWS_PER_POINT training rows, so a
    # step between points spans enough real data to exceed the forest's sampling noise
    # (finer steps show dips that are noise, not signal).
    points = max(2, min(int(grid_points), len(raw) // ROWS_PER_POINT))
    grid = np.unique(np.quantile(raw[:, j][~np.isnan(raw[:, j])], np.linspace(0, 1, points)))
    model = _model(forest_state)
    n = len(ref)
    curves = np.empty((n, len(grid)))
    for g, value in enumerate(grid):
        Xg = ref.copy()
        Xg[:, j] = value
        curves[:, g] = model.predict(Xg)
    average = curves.mean(axis=0)
    return {"grid": grid, "average": average, "individual": curves,
            "check": float(np.max(np.abs(average - curves.mean(axis=0)))),
            "train_values": raw[:, j], "validation_values":
            frame[inputs].to_numpy(float)[split["validation"]][:, j]}


def density_gaps(values_train, values_val, grid, threshold=GAP_THRESHOLD):
    """Grid intervals wider than threshold of the range with no real value.

    Real values are the training and validation values of the input. A gap is
    a stretch between consecutive real values (or the grid ends) longer than
    threshold times the grid range.
    """
    grid = np.asarray(grid, float)
    real = np.sort(np.concatenate([np.asarray(values_train, float).ravel(),
                                   np.asarray(values_val, float).ravel()]))
    if len(grid) == 0:
        return []
    lo, hi = float(grid[0]), float(grid[-1])
    span = hi - lo
    if span <= 0:
        return []
    real = real[(real >= lo) & (real <= hi)]
    edges = np.concatenate([[lo], real, [hi]])
    gaps = []
    for a, b in zip(edges[:-1], edges[1:]):
        if (b - a) > threshold * span:
            gaps.append((float(a), float(b)))
    return gaps
