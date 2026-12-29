"""Comparison of found and true coefficients and error measures."""
import numpy as np


def compare_coefficients(found, true, names, threshold):
    """Per-term rows: status found, missed or added, with the coefficient values.

    A term is found when both the true and found coefficient are non-zero in
    the same equation; missed when only the true one is non-zero; added when
    only the found one is non-zero. The display threshold is used to decide
    what counts as non-zero in the found model.
    """
    found = np.asarray(found, dtype=float)
    true = np.asarray(true, dtype=float)
    rows = []
    for i, name in enumerate(names):
        for j in range(found.shape[1]):
            f, t_val = found[i, j], true[i, j]
            f_on = abs(f) >= threshold
            t_on = abs(t_val) > 0
            if t_on and f_on:
                status = "found"
            elif t_on:
                status = "missed"
            elif f_on:
                status = "added"
            else:
                continue
            rows.append({"term": name, "state": j, "status": status,
                         "found": float(f), "true": float(t_val)})
    return rows


def relative_rmse(pred, truth):
    """Root mean square error relative to the RMS of the truth."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    denom = np.sqrt(np.mean(truth ** 2))
    if denom == 0:
        raise ValueError("truth has zero norm; relative RMSE undefined")
    return float(np.sqrt(np.mean((pred - truth) ** 2)) / denom)


def coefficient_error(found, true):
    """Relative Frobenius error of the coefficient matrix."""
    denom = np.linalg.norm(true)
    if denom == 0:
        return float(np.linalg.norm(found))
    return float(np.linalg.norm(np.asarray(found) - np.asarray(true)) / denom)
