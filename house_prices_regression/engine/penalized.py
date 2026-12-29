"""Ridge, lasso and unpenalized least-squares fits on standardized design matrices.

All penalized fits use the loss (1/(2n)) * sum((y - b0 - Xb)^2) + lambda * P(b),
so ridge (closed form n*lambda*I) and sklearn Lasso (alpha=lambda) share one
lambda scale.
"""

import numpy as np
from sklearn.linear_model import Lasso

LASSO_TOL = 1e-10
LASSO_MAX_ITER = 200000


def _center(X: np.ndarray, y: np.ndarray):
    """Center X and y; the intercept is never penalized."""
    xm = X.mean(axis=0)
    ym = y.mean()
    return X - xm, y - ym, xm, ym


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Closed-form ridge on centered data: b = (X'X + n*lam*I)^-1 X'y."""
    n, p = X.shape
    Xc, yc, _, _ = _center(X, y)
    A = Xc.T @ Xc + n * lam * np.eye(p)
    return np.linalg.solve(A, Xc.T @ yc)


def ridge_path(X: np.ndarray, y: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """Ridge coefficients for each lambda; returns array (len(lambdas), p)."""
    return np.vstack([ridge_fit(X, y, float(lam)) for lam in lambdas])


def lasso_fit(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Lasso via sklearn coordinate descent; can return exact zeros."""
    model = Lasso(alpha=float(lam), fit_intercept=True, tol=LASSO_TOL,
                  max_iter=LASSO_MAX_ITER)
    model.fit(X, y)
    return np.asarray(model.coef_, dtype=float)


def lasso_path(X: np.ndarray, y: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """Lasso coefficients over a lambda grid with warm start.

    Lambdas are visited from largest to smallest so each fit starts from a
    sparser solution; the result is returned in the original lambda order.
    """
    lambdas = np.asarray(lambdas, dtype=float)
    order = np.argsort(-lambdas)
    out = np.zeros((len(lambdas), X.shape[1]))
    model = Lasso(alpha=float(lambdas[order[0]]), fit_intercept=True,
                  tol=LASSO_TOL, max_iter=LASSO_MAX_ITER, warm_start=True)
    for idx in order:
        model.set_params(alpha=float(lambdas[idx]))
        model.fit(X, y)
        out[idx] = model.coef_
    return out


def unpenalized_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares via SVD-based lstsq on centered data (stable and rank-safe)."""
    Xc, yc, _, _ = _center(X, y)
    coef, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
    return coef


def intercept_from(coef_std: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Intercept on the standardized scale: y_mean - x_mean . b."""
    return float(y.mean() - X.mean(axis=0) @ coef_std)


def to_dollars_per_unit(b_std: np.ndarray, mean: np.ndarray, sd: np.ndarray,
                        intercept_std: float):
    """Convert standardized coefficients back to dollars per original unit.

    b_orig = b_std / sd and b0 = b0_std - sum(b_std * mean / sd).
    """
    b_orig = b_std / sd
    b0 = float(intercept_std - np.sum(b_std * mean / sd))
    return b_orig, b0
