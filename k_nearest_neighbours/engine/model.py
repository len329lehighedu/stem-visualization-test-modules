"""Engine: validation, runs, error curves, boundary and queries."""
import numpy as np

from engine.datasets import make_layout, validate_layout, validate_n, validate_noise
from engine.knn import knn_all_k, query_neighbours

BASE_SEED = 1000
TEST_SIZE = 400
TEST_SEED = 77
K_CAP = 99
GRID = 100


class Engine:
    """Holds the kNN logic and a one-entry run cache."""

    def __init__(self):
        self._cache_key = None
        self._cache_run = None
        self._test_cache = {}
        self._grid_cache = {}

    # validation -----------------------------------------------------------
    @staticmethod
    def validate_k(k, n_train):
        """Raise ValueError unless 1 <= k <= min(n_train, 99)."""
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
            raise ValueError("k must be an integer.")
        limit = min(n_train, K_CAP)
        if k < 1 or k > limit:
            raise ValueError(f"k must be between 1 and {limit}; got {k}.")

    # runs -----------------------------------------------------------------
    def build_run(self, layout, n_train, label_noise, resample_counter):
        """Generate train and test sets and all-k error curves; cached per settings."""
        validate_layout(layout)
        validate_n(n_train)
        validate_noise(label_noise)
        if resample_counter < 0:
            raise ValueError("resample_counter must be 0 or more.")
        key = (layout, int(n_train), round(float(label_noise), 6), int(resample_counter))
        if self._cache_key == key:
            return self._cache_run
        seed = BASE_SEED + int(resample_counter)
        train_x, train_y = make_layout(layout, int(n_train), seed, float(label_noise))
        test_x, test_y = self._test_set(layout)
        k_max = min(int(n_train), K_CAP)
        pred_train = knn_all_k(train_x, train_y, train_x, k_max)
        pred_test = knn_all_k(train_x, train_y, test_x, k_max)
        train_err = np.mean(pred_train != train_y[None, :], axis=1)
        test_err = np.mean(pred_test != test_y[None, :], axis=1)
        run = {
            "layout": layout,
            "n_train": int(n_train),
            "label_noise": float(label_noise),
            "resample_counter": int(resample_counter),
            "train_seed": seed,
            "test_seed": TEST_SEED,
            "train_x": train_x,
            "train_y": train_y,
            "test_x": test_x,
            "test_y": test_y,
            "k_max": k_max,
            "train_error": train_err,
            "test_error": test_err,
            "best_k": self._best_k_from_curve(test_err),
        }
        self._cache_key = key
        self._cache_run = run
        self._grid_cache = {}
        return run

    def _test_set(self, layout):
        """Clean test set for a layout, generated once per layout."""
        if layout not in self._test_cache:
            self._test_cache[layout] = make_layout(layout, TEST_SIZE, TEST_SEED, 0.0)
        return self._test_cache[layout]

    @staticmethod
    def _best_k_from_curve(test_err):
        """Smallest k (1-based) with the minimum test error."""
        return int(np.argmin(test_err)) + 1

    def best_k(self, run):
        """Argmin of the test error curve; smallest k on ties."""
        return self._best_k_from_curve(run["test_error"])

    # boundary and queries -------------------------------------------------
    def boundary_grid(self, run, k):
        """Predict on a 100x100 grid over the data range; returns (xx, yy, pred)."""
        self.validate_k(k, run["n_train"])
        cache_key = (run["layout"], run["n_train"], run["label_noise"], run["resample_counter"], int(k))
        if cache_key in self._grid_cache:
            return self._grid_cache[cache_key]
        both = np.vstack([run["train_x"], run["test_x"]])
        lo = both.min(axis=0) - 0.5
        hi = both.max(axis=0) + 0.5
        xs = np.linspace(lo[0], hi[0], GRID)
        ys = np.linspace(lo[1], hi[1], GRID)
        xx, yy = np.meshgrid(xs, ys)
        q = np.column_stack([xx.ravel(), yy.ravel()])
        pred = knn_all_k(run["train_x"], run["train_y"], q, int(k))[int(k) - 1]
        result = (xx, yy, pred.reshape(GRID, GRID))
        self._grid_cache[cache_key] = result
        return result

    def query(self, run, k, point):
        """Neighbour details for a clicked point."""
        self.validate_k(k, run["n_train"])
        return query_neighbours(run["train_x"], run["train_y"], point, int(k))

    def test_misclassified(self, run, k):
        """Boolean mask of test points predicted wrongly at k."""
        self.validate_k(k, run["n_train"])
        pred = knn_all_k(run["train_x"], run["train_y"], run["test_x"], int(k))[int(k) - 1]
        return pred != run["test_y"]

    def accuracy_table(self, run, k):
        """List of (measure, value) for training and test accuracy and counts at k."""
        self.validate_k(k, run["n_train"])
        kk = int(k) - 1
        n_tr = len(run["train_y"])
        n_te = len(run["test_y"])
        tr_err_n = int(round(run["train_error"][kk] * n_tr))
        te_err_n = int(round(run["test_error"][kk] * n_te))
        return [
            ("training accuracy", 1.0 - tr_err_n / n_tr),
            ("test accuracy", 1.0 - te_err_n / n_te),
            ("training errors (count)", tr_err_n),
            ("test errors (count)", te_err_n),
        ]
