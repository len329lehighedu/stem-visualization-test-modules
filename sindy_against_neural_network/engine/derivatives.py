"""Derivative estimation per segment. Edge samples are dropped so no information crosses the split."""
import numpy as np
from scipy.signal import savgol_filter

SG_WINDOW = 21
SG_POLY = 3


def estimate_derivatives(X, dt, method):
    """Estimate dX/dt on one segment.

    Returns (dX, row_slice) where dX has shape (m_valid, n) and row_slice selects the
    matching rows of X (edge samples removed). method is 'central' or 'savgol'.
    """
    X = np.asarray(X, dtype=float)
    if X.shape[0] < 3:
        raise ValueError("segment too short to differentiate")
    if method == "central":
        Xs = X
    elif method == "savgol":
        if X.shape[0] < SG_WINDOW:
            raise ValueError("segment needs at least %d samples for Savitzky-Golay" % SG_WINDOW)
        Xs = savgol_filter(X, SG_WINDOW, SG_POLY, axis=0)
    else:
        raise ValueError("unknown derivative method: " + str(method))
    dX_full = np.gradient(Xs, dt, axis=0)
    # Drop the edge samples where the one-sided stencil is used; keep interior rows.
    dX = dX_full[1:-1]
    row_slice = slice(1, X.shape[0] - 1)
    return dX, row_slice
