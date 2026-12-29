"""Depth sweep for the Overfitting tab: training and validation MAE against tree depth.

The forest is refitted at every depth on the training part of the existing split;
only MAE and predictions are stored, never the forests, to keep memory low.
Never imports Bokeh.
"""
import numpy as np

from engine.forest import fit_forest
from engine.metrics import plot_sample
from engine.splits import make_split

DEPTHS = list(range(1, 21)) + [None]  # None is unlimited depth, drawn last
GAP_FRACTION = 0.10  # gap start: first depth where the gap exceeds this share of validation MAE
SCATTER_CAP = 5000


def _mae(pred, target):
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(target, float))))


def depth_sweep(data, n_trees, split_name, seed):
    """Fit the forest at every depth in DEPTHS and collect errors.

    data: the filtered frame used by the Train tab (already validated).
    split_name: 'random' or 'catalyst_grouped' (mapped to the splits module names).
    Returns depths, train_mae, val_mae (arrays aligned with depths), the
    per-depth validation and training predictions and measured values, and
    best_depth and gap_start.
    """
    method = {"random": "random", "catalyst_grouped": "by_catalyst"}.get(split_name)
    if method is None:
        raise ValueError(f"Unknown split name: {split_name}")
    inputs = data.attrs.get("inputs")
    if not inputs:
        raise ValueError("The sweep needs the input columns in data.attrs['inputs'].")
    split = make_split(data, method, 0.2, seed)
    depths = list(DEPTHS)
    train_mae, val_mae = [], []
    val_pred, val_true, tr_pred, tr_true = {}, {}, {}, {}
    for depth in depths:
        # One thread per forest: the sweep fits 21 small forests, and a process
        # pool per fit costs more than the fit itself. The forest is unchanged.
        fit = fit_forest(data, split, inputs, n_trees,
                         depth if depth is not None else 10**6, seed, n_jobs=1)
        preds, targets = fit["predictions"], fit["targets"]
        train_mae.append(_mae(preds["train"], targets["train"]))
        val_mae.append(_mae(preds["validation"], targets["validation"]))
        val_pred[depth] = np.asarray(preds["validation"], float)
        val_true[depth] = np.asarray(targets["validation"], float)
        tr_pred[depth] = np.asarray(preds["train"], float)
        tr_true[depth] = np.asarray(targets["train"], float)
    train_mae = np.asarray(train_mae, float)
    val_mae = np.asarray(val_mae, float)
    return {
        "depths": depths,
        "train_mae": train_mae,
        "val_mae": val_mae,
        "best_depth": best_depth(depths, val_mae),
        "gap_start": gap_start(depths, train_mae, val_mae),
        "val_pred": val_pred, "val_true": val_true,
        "train_pred": tr_pred, "train_true": tr_true,
        "seed": int(seed), "n_trees": int(n_trees), "split": split_name,
    }


def best_depth(depths, val_mae):
    """Depth with the lowest validation MAE; ties go to the shallower depth."""
    val_mae = np.asarray(val_mae, float)
    best = int(np.argmin(val_mae))
    ties = np.flatnonzero(val_mae == val_mae[best])
    # depths are ordered shallow to unlimited, so the first tie is the shallowest
    return depths[int(ties[0])]


def gap_start(depths, train_mae, val_mae):
    """First depth where validation MAE minus training MAE exceeds 10 percent of validation MAE."""
    train_mae = np.asarray(train_mae, float)
    val_mae = np.asarray(val_mae, float)
    over = np.flatnonzero((val_mae - train_mae) > GAP_FRACTION * val_mae)
    return depths[int(over[0])] if len(over) else None


def cached_sweep(storage, key, compute):
    """Return the sweep stored under key, computing it once with compute()."""
    cache = storage.setdefault("overfit_sweeps", {})
    if key not in cache:
        cache[key] = compute()
    return cache[key]


def scatter_at_depth(sweep, depth):
    """Measured and predicted arrays at one depth, for training and validation points.

    Large splits are subsampled with plot_sample; measured and predicted stay aligned.
    """
    if depth not in sweep["val_pred"]:
        raise ValueError(f"Depth {depth} is not in the sweep.")
    out = {}
    for part, pred_key, true_key in (("validation", "val_pred", "val_true"),
                                     ("training", "train_pred", "train_true")):
        pred = sweep[pred_key][depth]
        true = sweep[true_key][depth]
        idx = plot_sample(len(true), sweep["seed"], cap=SCATTER_CAP)
        out[part] = {"measured": true[idx], "predicted": pred[idx]}
    return out
