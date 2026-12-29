"""Core linear PCA via SVD, projections and reconstruction.

All functions are pure. A fit is a plain dict and is never refitted when
controls change; the tabs only read it.

Definitions:
- Centring uses the column mean. Standardizing divides by the sample std (ddof=1).
- Eigenvalues are S^2 / (n - 1), the sample variances of the scores.
- Reconstruction error is the mean squared error over all entries, in original units.
"""
from typing import Dict, List, Tuple

import numpy as np

SUBSAMPLE_ROWS = 5000
SEED = 0


def subsample_rows(X: np.ndarray, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Keep at most SUBSAMPLE_ROWS rows, chosen with a fixed seed.

    Returns (kept matrix, kept row positions, whether subsampling happened).
    """
    if X.shape[0] <= SUBSAMPLE_ROWS:
        return X, rows, False
    rng = np.random.default_rng(SEED)
    keep = np.sort(rng.choice(X.shape[0], SUBSAMPLE_ROWS, replace=False))
    return X[keep], rows[keep], True


def fit_svd(X: np.ndarray, standardize: bool) -> Dict:
    """Run PCA on a complete numeric matrix X (rows are observations).

    Returns a dict with loadings (V^T, rows are components), eigenvalues,
    variance ratios, scores, mean and scale vectors.
    Sign convention: each component's largest-absolute loading is positive.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if n < 3:
        raise ValueError("PCA needs at least 3 complete rows.")
    mean = X.mean(axis=0)
    Xc = X - mean
    if standardize:
        scale = X.std(axis=0, ddof=1)
        if np.any(scale == 0):
            raise ValueError("A constant column cannot be standardized; exclude it first.")
        Xc = Xc / scale
    else:
        scale = np.ones(p)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    signs = np.ones(Vt.shape[0])
    for k in range(Vt.shape[0]):
        idx = int(np.argmax(np.abs(Vt[k])))
        if Vt[k, idx] < 0:
            signs[k] = -1.0
    Vt = Vt * signs[:, None]
    scores = Xc @ Vt.T
    eig = S ** 2 / (n - 1)
    total = eig.sum()
    ratios = eig / total if total > 0 else np.zeros_like(eig)
    if Vt.shape[0] < p:
        Vt = np.vstack([Vt, np.zeros((p - Vt.shape[0], p))])
        eig = np.concatenate([eig, np.zeros(p - eig.size)])
        ratios = np.concatenate([ratios, np.zeros(p - ratios.size)])
        scores = np.hstack([scores, np.zeros((n, p - scores.shape[1]))])
    return {
        "loadings": Vt,
        "eigenvalues": eig,
        "ratios": ratios,
        "scores": scores,
        "mean": mean,
        "scale": scale,
        "standardize": bool(standardize),
        "n": n,
        "p": p,
    }


def project(fit: Dict, angle_deg: float, kx: int, ky: int) -> Dict:
    """Project the scores of components kx and ky onto a unit direction at angle_deg.

    Components are 1-based. Returns projected values, captured variance (ddof=1),
    and a sweep over 0 to 180 degrees in 1-degree steps.
    """
    S2 = fit["scores"][:, [kx - 1, ky - 1]]
    u = _unit(angle_deg)
    proj = S2 @ u
    captured = float(np.var(proj, ddof=1))
    sweep_angles = np.arange(0, 181, 1.0)
    sweep = np.array([np.var(S2 @ _unit(a), ddof=1) for a in sweep_angles])
    return {"projection": proj, "captured": captured, "sweep_angles": sweep_angles, "sweep": sweep, "axis": u}


def _unit(angle_deg: float) -> np.ndarray:
    t = np.deg2rad(float(angle_deg))
    return np.array([np.cos(t), np.sin(t)])


def reconstruct(fit: Dict, k: int) -> Tuple[np.ndarray, None]:
    """Rebuild all rows from the first k components, in original units.

    Returns (reconstruction matrix, None); the error is computed by reconstruction_error.
    """
    if not 1 <= k <= fit["p"]:
        raise ValueError(f"Components kept must be between 1 and {fit['p']}.")
    Xc_hat = fit["scores"][:, :k] @ fit["loadings"][:k]
    return Xc_hat * fit["scale"] + fit["mean"], None


def reconstruction_error(fit: Dict, X: np.ndarray, k: int) -> float:
    """Mean squared reconstruction error in original units for k components."""
    recon, _ = reconstruct(fit, k)
    return float(np.mean((np.asarray(X, dtype=float) - recon) ** 2))


def error_curve(fit: Dict, X: np.ndarray) -> List[float]:
    """Mean squared reconstruction error for k = 1..p."""
    return [reconstruction_error(fit, X, k) for k in range(1, fit["p"] + 1)]
