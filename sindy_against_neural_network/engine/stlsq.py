"""Sequentially thresholded least squares (STLSQ), implemented in numpy."""
import numpy as np


def _ridge_solve(A, b, alpha):
    """Solve (A^T A + alpha I) x = A^T b."""
    n = A.shape[1]
    return np.linalg.solve(A.T @ A + alpha * np.eye(n), A.T @ b)


def stlsq(Theta, dX, threshold, ridge_alpha, max_iter=10):
    """Fit dX = Theta Xi with sparse hard-thresholding.

    Columns of Theta are scaled internally for conditioning; the threshold is applied to
    coefficients in original units. Returns (Xi of shape (p, n), active counts per equation).
    """
    Theta = np.asarray(Theta, dtype=float)
    dX = np.asarray(dX, dtype=float)
    p, n = Theta.shape[1], dX.shape[1]
    scale = np.linalg.norm(Theta, axis=0)
    scale[scale == 0] = 1.0
    Ts = Theta / scale
    Xi = np.zeros((p, n))
    for k in range(n):
        b = dX[:, k]
        support = np.ones(p, dtype=bool)
        w = np.zeros(p)
        for _ in range(max_iter):
            idx = np.flatnonzero(support)
            if idx.size == 0:
                w = np.zeros(p)
                break
            w_new = np.zeros(p)
            w_new[idx] = _ridge_solve(Ts[:, idx], b, ridge_alpha)
            # Threshold on original-unit coefficients.
            coef = w_new / scale
            new_support = np.abs(coef) >= threshold
            new_support &= support
            w = w_new
            if np.array_equal(new_support, support):
                break
            support = new_support
            w = np.zeros(p)
        # Final refit on survivors so the returned coefficients are the last solve.
        idx = np.flatnonzero(support)
        coef_k = np.zeros(p)
        if idx.size > 0:
            wk = _ridge_solve(Ts[:, idx], b, ridge_alpha)
            coef_k[idx] = wk / scale[idx]
        Xi[:, k] = coef_k
    active = np.count_nonzero(Xi, axis=0)
    return Xi, active
