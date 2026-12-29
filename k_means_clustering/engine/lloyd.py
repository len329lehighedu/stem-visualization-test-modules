"""Pure NumPy Lloyd iteration; also the independent oracle (no sklearn)."""
import numpy as np


def assign(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Index of the nearest centroid for each point (Euclidean)."""
    d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def update(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Mean of each cluster; an empty cluster keeps its previous centroid."""
    new = centroids.copy()
    for k in range(centroids.shape[0]):
        members = X[labels == k]
        if len(members):
            new[k] = members.mean(axis=0)
    return new


def wcss(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
    """Within-cluster sum of squares."""
    return float(((X - centroids[labels]) ** 2).sum())


def lloyd_steps(X: np.ndarray, init_centroids: np.ndarray, max_iter: int = 100, tol: float = 1e-4) -> list:
    """Run Lloyd's algorithm and record every state.

    Each state is a dict with: step, labels (assignment made at this step),
    centroids (after the update), displacement (max centroid move this step).
    Stops when centroids stop moving within tol or after max_iter.
    """
    centroids = np.asarray(init_centroids, dtype=float).copy()
    states = []
    for step in range(1, max_iter + 1):
        labels = assign(X, centroids)
        new = update(X, labels, centroids)
        displacement = float(np.max(np.linalg.norm(new - centroids, axis=1)))
        states.append({"step": step, "labels": labels, "centroids": new.copy(),
                       "displacement": displacement})
        centroids = new
        if displacement <= tol:
            break
    return states


def initial_centroids(X: np.ndarray, K: int, seed: int) -> np.ndarray:
    """K distinct random data points used as the start for the step view."""
    unique = np.unique(X, axis=0)
    if K > len(unique):
        raise ValueError(f"K={K} is larger than the number of distinct rows ({len(unique)}).")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(unique), size=K, replace=False)
    return unique[idx].copy()
