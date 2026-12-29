"""Sequentially thresholded least squares with column scaling."""
import numpy as np


def stlsq(theta, dxdt, threshold, iterations=10):
    """Fit dxdt ~ theta @ Xi with hard thresholding, returning Xi in unscaled units.

    The fit is done on unit-norm columns of theta for numerical stability, but
    the threshold is applied to the coefficients in their own (unscaled) units,
    so it means the same thing as the slider and the coefficient table. Each
    state equation is refit on its surviving terms after every pruning step.
    """
    theta = np.asarray(theta, dtype=float)
    dxdt = np.asarray(dxdt, dtype=float)
    norms = np.linalg.norm(theta, axis=0)
    norms[norms == 0] = 1.0
    scaled = theta / norms
    n_terms, n_states = theta.shape[1], dxdt.shape[1]
    xi_s = np.linalg.lstsq(scaled, dxdt, rcond=None)[0]
    for _ in range(iterations):
        keep = np.abs(xi_s / norms[:, None]) >= threshold
        xi_s = np.zeros((n_terms, n_states))
        for j in range(n_states):
            if keep[:, j].any():
                xi_s[keep[:, j], j] = np.linalg.lstsq(scaled[:, keep[:, j]], dxdt[:, j], rcond=None)[0]
    xi = xi_s / norms[:, None]
    xi[np.abs(xi) < threshold] = 0.0  # final pruning of the last refit
    return xi.reshape(n_terms, n_states)


def prune(xi_scaled, threshold):
    """Zero the coefficients below threshold in an already fitted matrix."""
    out = np.array(xi_scaled, dtype=float, copy=True)
    out[np.abs(out) < threshold] = 0.0
    return out
