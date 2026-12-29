"""K-means engine built on scikit-learn KMeans, with a fixed-start path."""
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from engine.lloyd import lloyd_steps, assign, update, wcss
from engine.prepare import standardize_with

K_MIN, K_MAX = 1, 10
N_INIT = 10
MAX_ITER = 100
TOL = 1e-4


@dataclass
class FitResult:
    """Clustering result."""
    labels: np.ndarray
    centroids: np.ndarray
    wcss: float
    n_clusters: int
    seed: int | None


def _check_k(X: np.ndarray, K: int) -> None:
    if not (K_MIN <= K <= K_MAX):
        raise ValueError(f"K must be between {K_MIN} and {K_MAX}.")
    unique = len(np.unique(X, axis=0))
    if K > unique:
        raise ValueError(f"K={K} is larger than the number of distinct rows ({unique}). Choose a smaller K.")


class KMeansEngine:
    """K-means for two-column data.

    Stores the standardization parameters of the last fit so predict can reuse them.
    """

    def __init__(self) -> None:
        self.means = None
        self.sds = None
        self.last = None

    def fit(self, X: np.ndarray, K: int, seed: int) -> FitResult:
        """Main fit: sklearn KMeans with k-means++ and n_init=10."""
        _check_k(X, K)
        model = KMeans(n_clusters=K, init="k-means++", n_init=N_INIT, max_iter=MAX_ITER,
                       tol=TOL, random_state=seed)
        model.fit(X)
        result = FitResult(labels=model.labels_.copy(), centroids=model.cluster_centers_.copy(),
                           wcss=float(model.inertia_), n_clusters=K, seed=seed)
        self.last = result
        return result

    def fit_from_start(self, X: np.ndarray, K: int, init_centroids: np.ndarray) -> FitResult:
        """Fixed-start Lloyd run (oracle path, no sklearn)."""
        _check_k(X, K)
        init = np.asarray(init_centroids, dtype=float)
        if init.shape != (K, X.shape[1]):
            raise ValueError("Initial centroids must have shape (K, 2).")
        states = lloyd_steps(X, init, max_iter=MAX_ITER, tol=TOL)
        final = states[-1]
        labels = assign(X, final["centroids"])
        centroids = update(X, labels, final["centroids"])
        return FitResult(labels=labels, centroids=centroids,
                         wcss=wcss(X, labels, centroids), n_clusters=K, seed=None)

    def single_start(self, X: np.ndarray, K: int, seed: int) -> FitResult:
        """One k-means++ start with the given seed (restart comparison)."""
        _check_k(X, K)
        model = KMeans(n_clusters=K, init="k-means++", n_init=1, max_iter=MAX_ITER,
                       tol=TOL, random_state=seed)
        model.fit(X)
        return FitResult(labels=model.labels_.copy(), centroids=model.cluster_centers_.copy(),
                         wcss=float(model.inertia_), n_clusters=K, seed=seed)

    def elbow(self, X: np.ndarray, seed: int) -> np.ndarray:
        """WCSS for K=1..10 with the same settings as fit."""
        unique = len(np.unique(X, axis=0))
        values = []
        for K in range(K_MIN, K_MAX + 1):
            if K > unique:
                raise ValueError(f"K={K} is larger than the number of distinct rows ({unique}).")
            model = KMeans(n_clusters=K, init="k-means++", n_init=N_INIT, max_iter=MAX_ITER,
                           tol=TOL, random_state=seed)
            model.fit(X)
            values.append(float(model.inertia_))
        return np.array(values)

    def set_standardization(self, means: np.ndarray, sds: np.ndarray) -> None:
        """Store the standardization parameters of the fitted rows."""
        self.means = np.asarray(means, dtype=float)
        self.sds = np.asarray(sds, dtype=float)

    def predict(self, points: np.ndarray, centroids: np.ndarray | None = None) -> np.ndarray:
        """Nearest fitted centroid for new points, using stored standardization."""
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("New points must have exactly two columns in the same order.")
        if not np.all(np.isfinite(pts)):
            raise ValueError("New points must be finite numbers.")
        if centroids is None:
            if self.last is None:
                raise ValueError("Fit the model before predicting.")
            centroids = self.last.centroids
        if self.means is not None and self.sds is not None and self.last is not None and self.last.centroids is not None:
            if self._standardized:
                pts = standardize_with(pts, self.means, self.sds)
        return assign(pts, np.asarray(centroids, dtype=float))

    _standardized = False
