"""Engine: owns the train/test split, fits, caches runs and produces plot data."""

import numpy as np
import pandas as pd

from engine.data import ALL_FEATURES, TRUE_COEF, builtin_houses, to_csv_text
from engine.check_datafile import validate_dataframe
from engine.features import build_design, feature_names
from engine.penalized import (intercept_from, lasso_fit, lasso_path,
                              ridge_fit, ridge_path, to_dollars_per_unit,
                              unpenalized_fit)
from engine.residuals import ols_line

# Prices are in dollars, so the penalty that zeroes all coefficients is near
# 1e5 (log10 about 5). The grid must reach that range or the test-error minimum
# sits on its edge; 10^6 is the top of the grid.
LAMBDA_GRID_LOG = np.linspace(-3.0, 6.0, 60)
CURVE_POINTS = 200


def split_mask(n: int, test_fraction: float, seed: int) -> np.ndarray:
    """Boolean mask, True for training rows; fixed-seed random hold-out."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(round(test_fraction * n))
    n_test = min(max(n_test, 1), n - 1)
    test_idx = perm[:n_test]
    mask = np.ones(n, dtype=bool)
    mask[test_idx] = False
    return mask


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((y - pred) ** 2)))


class Engine:
    """Coordinates the engine modules; all tabs go through this class."""

    def __init__(self):
        self.data = builtin_houses()

    def set_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and store an uploaded or edited table."""
        self.data = validate_dataframe(df)
        return self.data

    def csv_text(self) -> str:
        """CSV text of the current data with full precision."""
        return to_csv_text(self.data)

    def fit(self, config: dict) -> dict:
        """Fit the penalized model and compute all quantities needed by the tabs.

        config keys: penalty_type, log10_lambda, poly_degree, selected_features,
        standardize, add_duplicate, test_fraction, random_seed. Returns a run
        dict holding dollar coefficients, errors, residuals and path arrays.
        """
        df = self.data
        features = list(config.get("selected_features", ALL_FEATURES))
        if not features:
            raise ValueError("At least one feature must be selected.")
        seed = int(config.get("random_seed", 0))
        mask = split_mask(len(df), float(config.get("test_fraction", 0.3)), seed)
        X, y, stats = build_design(df, features, int(config.get("poly_degree", 1)),
                                   bool(config.get("add_duplicate", False)),
                                   bool(config.get("standardize", True)),
                                   mask, seed)
        Xtr, ytr = X[mask], y[mask]
        Xte, yte = X[~mask], y[~mask]
        penalty = config.get("penalty_type", "ridge")
        lam = 10.0 ** float(config.get("log10_lambda", 1.0))
        if penalty == "lasso":
            b_std = lasso_fit(Xtr, ytr, lam)
        elif penalty == "ridge":
            b_std = ridge_fit(Xtr, ytr, lam)
        else:
            raise ValueError(f"Unknown penalty type: {penalty}")
        b0_std = intercept_from(b_std, Xtr, ytr)
        pred_tr = b0_std + Xtr @ b_std
        pred_te = b0_std + Xte @ b_std if len(yte) else np.array([])
        b_dollar, b0 = to_dollars_per_unit(b_std, stats["mean"], stats["sd"], b0_std)
        unpen_std = unpenalized_fit(Xtr, ytr)
        unpen_b0_std = intercept_from(unpen_std, Xtr, ytr)
        unpen_dollar, unpen_b0 = to_dollars_per_unit(unpen_std, stats["mean"],
                                                     stats["sd"], unpen_b0_std)
        grid_errors = self.lambda_grid_errors(Xtr, ytr, Xte, yte, penalty)
        return {
            "run_id": f"{penalty}-{config.get('log10_lambda', 1.0)}-{seed}",
            "config": dict(config),
            "features": stats["names"],
            "coef_std": b_std,
            "coef_dollars": b_dollar,
            "intercept": b0,
            "unpen_coef_dollars": unpen_dollar,
            "unpen_intercept": unpen_b0,
            "train_rmse": rmse(ytr, pred_tr),
            "test_rmse": rmse(yte, pred_te) if len(yte) else float("nan"),
            "mask": mask,
            "stats": stats,
            "grid_errors": grid_errors,
        }

    def lambda_grid_errors(self, Xtr, ytr, Xte, yte, penalty: str) -> dict:
        """Train and test RMSE over the 60-point log10 lambda grid."""
        lambdas = 10.0 ** LAMBDA_GRID_LOG
        if penalty == "lasso":
            coefs = lasso_path(Xtr, ytr, lambdas)
        else:
            coefs = ridge_path(Xtr, ytr, lambdas)
        train, test = [], []
        for b in coefs:
            b0 = float(ytr.mean() - Xtr.mean(axis=0) @ b)
            train.append(rmse(ytr, b0 + Xtr @ b))
            test.append(rmse(yte, b0 + Xte @ b) if len(yte) else float("nan"))
        return {"log10_lambda": LAMBDA_GRID_LOG.copy(), "train": np.array(train),
                "test": np.array(test)}

    def paths(self, config: dict) -> dict:
        """Ridge and lasso coefficient paths in dollars per unit over the grid."""
        df = self.data
        features = list(config.get("selected_features", ALL_FEATURES))
        seed = int(config.get("random_seed", 0))
        mask = split_mask(len(df), float(config.get("test_fraction", 0.3)), seed)
        X, y, stats = build_design(df, features, int(config.get("poly_degree", 1)),
                                   bool(config.get("add_duplicate", False)),
                                   bool(config.get("standardize", True)),
                                   mask, seed)
        Xtr, ytr = X[mask], y[mask]
        lambdas = 10.0 ** LAMBDA_GRID_LOG
        ridge_std = ridge_path(Xtr, ytr, lambdas)
        lasso_std = lasso_path(Xtr, ytr, lambdas)
        ridge_d = np.array([to_dollars_per_unit(b, stats["mean"], stats["sd"], 0.0)[0]
                            for b in ridge_std])
        lasso_d = np.array([to_dollars_per_unit(b, stats["mean"], stats["sd"], 0.0)[0]
                            for b in lasso_std])
        return {"log10_lambda": LAMBDA_GRID_LOG.copy(), "names": stats["names"],
                "ridge": ridge_d, "lasso": lasso_d}

    def predict_curve(self, run: dict, sizes: np.ndarray) -> np.ndarray:
        """Fitted price over a sqft grid, using the size-only (degree-aware) model.

        Only the sqft terms are used so the curve is one-dimensional; other
        features are held at their training means.
        """
        df = self.data
        cfg = run["config"]
        mask = run["mask"]
        stats = run["stats"]
        degree = int(cfg.get("poly_degree", 1))
        raw = df["sqft"].to_numpy()
        mu_s = raw[mask].mean()
        sd_s = raw[mask].std(ddof=0) or 1.0
        z = (sizes - mu_s) / sd_s
        names = stats["names"]
        b = run["coef_dollars"]
        b0 = run["intercept"]
        feat_means = {}
        for name, m, val in zip(names, stats["mean"], b):
            feat_means[name] = m
        out = np.full(len(sizes), b0, dtype=float)
        for name, coef in zip(names, b):
            if name.startswith("sqft^"):
                k = int(name.split("^")[1])
                out = out + coef * (z ** k) * 1.0
            elif name == "sqft":
                out = out + coef * sizes
            else:
                out = out + coef * feat_means[name]
        return out

    def size_grid(self) -> np.ndarray:
        """Evenly spaced sqft values for drawing the fitted curve."""
        x = self.data["sqft"].to_numpy()
        return np.linspace(x.min(), x.max(), CURVE_POINTS)

    def size_only_line(self):
        """Least-squares line of price against sqft on all rows."""
        return ols_line(self.data)

    def true_coefficients(self) -> dict:
        """Known generator coefficients used in tests and recovery checks."""
        return dict(TRUE_COEF)
