"""Next-experiment proposals: candidate pool, forest scores, exploit / explore / blended ranking and held-out reveal.

No Bokeh imports here, so everything is testable alone.
"""
import numpy as np
import pandas as pd

from engine.check_datafile import NAME, TARGET

VARIED_CANDIDATES = ["Temp", "CH4/O2", "CT"]
N_PROPOSALS = 5
DEDUP_FRACTION = 0.01


def _varied_names(data, catalyst_rows, inputs):
    """Varied variables: temperature and gas ratio, plus contact time if present.

    A variable with zero range inside the catalyst is dropped; a variable that is
    not a forest input is also dropped.
    """
    names = []
    for col in VARIED_CANDIDATES:
        if col not in inputs or col not in data.columns:
            continue
        values = catalyst_rows[col].to_numpy(float)
        values = values[np.isfinite(values)]
        if len(values) and np.ptp(values) > 0:
            names.append(col)
    return names


def build_candidates(data, catalyst, seed, inputs, n_candidates=4000, grid=40):
    """Sample candidate conditions for one catalyst, inside its observed box.

    data: training rows (DataFrame) of the Train tab run, already filtered.
    inputs: the forest's input column names, in the forest's order.
    Non-varied inputs are held at the catalyst medians.
    Candidates whose full feature row equals a measured row after rounding to
    6 significant digits are dropped. Raises ValueError with a readable message
    when the catalyst has fewer than 3 rows or no varied variable has range.
    """
    if catalyst is None or str(catalyst) == "":
        raise ValueError("Choose a catalyst.")
    rows = data[data[NAME].astype(str) == str(catalyst)]
    if len(rows) < 3:
        raise ValueError(f"Catalyst '{catalyst}' has {len(rows)} training rows; at least 3 are needed.")
    varied = _varied_names(data, rows, inputs)
    if not varied:
        raise ValueError(f"Catalyst '{catalyst}' has zero range in every varied variable.")
    medians = rows[inputs].median().to_numpy(float)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    ranges = {v: (float(rows[v].min()), float(rows[v].max())) for v in varied}
    rng = np.random.default_rng(int(seed))

    def assemble(points):
        base = np.tile(medians, (len(points), 1))
        for j, name in enumerate(varied):
            base[:, inputs.index(name)] = points[:, j]
        return base

    lows = np.array([ranges[v][0] for v in varied])
    highs = np.array([ranges[v][1] for v in varied])
    points = lows + rng.random((n_candidates, len(varied))) * (highs - lows)
    features = assemble(points)
    measured = rows[inputs].to_numpy(float)
    measured_keys = {tuple(float(f"{v:.6g}") for v in row) for row in measured}
    keep = np.array([tuple(float(f"{v:.6g}") for v in row) not in measured_keys for row in features])
    features, points = features[keep], points[keep]
    if len(features) == 0:
        raise ValueError(f"Every candidate for '{catalyst}' matched a measured row.")
    # Grid over the first two varied variables, others at medians.
    gx = np.linspace(ranges[varied[0]][0], ranges[varied[0]][1], grid)
    if len(varied) > 1:
        gy = np.linspace(ranges[varied[1]][0], ranges[varied[1]][1], grid)
    else:
        gy = np.array([medians[inputs.index(varied[0])]])
    gxx, gyy = np.meshgrid(gx, gy)
    grid_points = np.tile(np.array([float(rows[v].median()) for v in varied]), (gxx.size, 1))
    grid_points[:, 0] = gxx.ravel()
    if len(varied) > 1:
        grid_points[:, 1] = gyy.ravel()
    grid_features = assemble(grid_points)
    measured_points = rows[varied].to_numpy(float)
    return {"candidates": pd.DataFrame(features, columns=inputs),
            "points": points, "varied": varied, "ranges": ranges,
            "measured": measured_points,
            "grid": pd.DataFrame(grid_features, columns=inputs),
            "grid_axes": (gx, gy), "catalyst": str(catalyst), "inputs": list(inputs)}


def score_candidates(forest, imputer_stats, candidates):
    """Per-candidate mean (mu) and std (sigma) over the forest's trees.

    imputer_stats is the fitted SimpleImputer (training-only medians). Returns a
    DataFrame with columns mu and sigma; raises if any value is not finite.
    """
    X = imputer_stats.transform(np.asarray(candidates, float))
    per_tree = np.stack([tree.predict(X) for tree in forest.estimators_], axis=0)
    mu = per_tree.mean(axis=0)
    sigma = per_tree.std(axis=0)
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(sigma))):
        raise ValueError("Non-finite forest scores for candidates.")
    return pd.DataFrame({"mu": mu, "sigma": sigma})


def _scale(values):
    """Min-max scaling; zeros when the range is zero."""
    values = np.asarray(values, float)
    span = np.ptp(values)
    if span == 0:
        return np.zeros_like(values)
    return (values - values.min()) / span


def _distances(points, measured, ranges, varied):
    """Euclidean distance in range-scaled varied space to the nearest measured row."""
    scale = np.array([ranges[v][1] - ranges[v][0] for v in varied], float)
    scale = np.where(scale > 0, scale, 1.0)
    if len(measured) == 0:
        return np.full(len(points), np.nan)
    p = points / scale
    m = measured / scale
    diff = p[:, None, :] - m[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)


def _pick(order, cand, points, varied, ranges, n):
    """Walk the rank order, skipping candidates within 1% of range of a chosen one on every variable."""
    chosen = []
    spans = np.array([ranges[v][1] - ranges[v][0] for v in varied], float)
    for i in order:
        ok = True
        for j in chosen:
            if np.all(np.abs(points[i] - points[j]) < DEDUP_FRACTION * spans):
                ok = False
                break
        if ok:
            chosen.append(int(i))
            if len(chosen) == n:
                break
    return chosen


def rank_proposals(scored, explore_weight, candidates_info, n=N_PROPOSALS):
    """Top proposals by expected yield, by uncertainty and by a blend.

    scored: output of score_candidates. candidates_info: output of build_candidates.
    explore_weight in [0, 1]. Returns dict with exploit, explore and blended lists;
    each is a list of dicts with the varied values, mu, sigma and distance, plus a
    mean_distance over the list. Ties are broken by index (stable sort).
    """
    b = float(explore_weight)
    if not 0.0 <= b <= 1.0:
        raise ValueError("explore_weight must lie between 0 and 1.")
    mu = scored["mu"].to_numpy(float)
    sigma = scored["sigma"].to_numpy(float)
    points = candidates_info["points"]
    varied = candidates_info["varied"]
    ranges = candidates_info["ranges"]
    measured = candidates_info["measured"]
    distance = _distances(points, measured, ranges, varied)
    blend = (1.0 - b) * _scale(mu) + b * _scale(sigma)
    orders = {
        "exploit": np.argsort(-mu, kind="stable"),
        "explore": np.argsort(-sigma, kind="stable"),
        "blended": np.argsort(-blend, kind="stable"),
    }
    out = {}
    for key, order in orders.items():
        idx = _pick(order, None, points, varied, ranges, n)
        rows = []
        for i in idx:
            entry = {v: float(points[i, j]) for j, v in enumerate(varied)}
            entry.update({"mu": float(mu[i]), "sigma": float(sigma[i]),
                          "distance": float(distance[i]), "index": int(i)})
            rows.append(entry)
        mean_dist = float(np.mean([r["distance"] for r in rows])) if rows else float("nan")
        out[key] = {"entries": rows, "mean_distance": mean_dist}
    out["explore_weight"] = b
    out["varied"] = varied
    return out


def match_held_out(entries, forest, imputer_stats, test_rows, varied, ranges, inputs, catalyst):
    """For each proposed condition, the nearest held-out real experiment of the same catalyst.

    Distance is range-scaled over the varied variables. Returns a list of dicts with
    the proposal rank, the matched real yield, the predicted yield at the proposal and
    the absolute error at the matched real row. Returns an empty list when there are
    no held-out rows of the catalyst.
    """
    test = test_rows[test_rows[NAME].astype(str) == str(catalyst)]
    if len(test) == 0 or not varied or not entries:
        return []
    scale = np.array([ranges[v][1] - ranges[v][0] for v in varied], float)
    scale = np.where(scale > 0, scale, 1.0)
    real = test[varied].to_numpy(float) / scale
    y_real = test[TARGET].to_numpy(float)
    X_real = imputer_stats.transform(test[inputs].to_numpy(float))
    real_pred = np.stack([t.predict(X_real) for t in forest.estimators_], axis=0).mean(axis=0)
    out = []
    for rank, e in enumerate(entries, start=1):
        p = np.array([e[v] for v in varied], float) / scale
        d = np.sqrt(((real - p) ** 2).sum(axis=1))
        j = int(np.argmin(d))
        out.append({"rank": rank, "proposal_mu": float(e["mu"]),
                    "real_yield": float(y_real[j]),
                    "real_pred": float(real_pred[j]),
                    "abs_error": float(abs(real_pred[j] - y_real[j])),
                    "distance": float(d[j])})
    return out


def uncertainty_reveal(forest, imputer_stats, test_rows, train_rows, inputs, catalyst=None):
    """Compare per-row tree spread with real errors on held-out rows.

    Far rows: test rows whose nearest training row of the same catalyst (range-scaled
    varied variables) is in the top quartile of test distances. Returns a message
    and no numbers when fewer than 5 test rows remain after filtering.
    """
    test = test_rows
    train = train_rows
    if catalyst is not None:
        test = test[test[NAME].astype(str) == str(catalyst)]
        train = train[train[NAME].astype(str) == str(catalyst)]
    if len(test) < 5:
        return {"message": f"Only {len(test)} held-out rows for this selection; at least 5 are needed."}
    if len(train) == 0:
        return {"message": "No training rows for this catalyst, so distances to training data are undefined."}
    X = imputer_stats.transform(test[inputs].to_numpy(float))
    per_tree = np.stack([t.predict(X) for t in forest.estimators_], axis=0)
    sigma = per_tree.std(axis=0)
    pred = per_tree.mean(axis=0)
    err = np.abs(pred - test[TARGET].to_numpy(float))
    varied = [c for c in ["Temp", "CH4/O2", "CT"] if c in inputs]
    scale = np.array([max(float(train[v].max() - train[v].min()), 1e-12) if len(train) else 1.0
                      for v in varied])
    if len(train) and varied:
        tr = train[varied].to_numpy(float) / scale
        te = test[varied].to_numpy(float) / scale
        dmin = np.sqrt(((te[:, None, :] - tr[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    else:
        dmin = np.zeros(len(test))
    far = dmin >= np.quantile(dmin, 0.75)
    order = np.argsort(sigma, kind="stable")
    third = max(1, len(sigma) // 3)
    low_idx, high_idx = order[:third], order[-third:]
    mae_low = float(err[low_idx].mean())
    mae_high = float(err[high_idx].mean())
    corr = float(np.corrcoef(sigma, err)[0, 1]) if np.ptp(sigma) > 0 and np.ptp(err) > 0 else float("nan")
    share = float((err[far] > mae_low).mean()) if far.any() else float("nan")
    return {"sigma": sigma, "abs_error": err, "far": far,
            "mae_high_sigma": mae_high, "mae_low_sigma": mae_low,
            "correlation": corr, "far_share_above_low_mae": share,
            "n": int(len(test))}
