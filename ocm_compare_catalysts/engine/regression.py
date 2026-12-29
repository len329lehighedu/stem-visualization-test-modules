"""Regression models and training."""
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .features import validate_selection
from .metrics import r2_rmse
from .splitting import grouped_split
from .data_io import check_min_rows

RIDGE_ALPHA = 1e-3
RF_TREES = 200


def build_regressor(model_name, seed):
    """Return an unfitted regressor for the model name."""
    if model_name == "linear":
        return LinearRegression()
    if model_name in ("poly2", "poly3"):
        degree = 2 if model_name == "poly2" else 3
        return Pipeline([
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=RIDGE_ALPHA)),
        ])
    if model_name == "random_forest":
        return RandomForestRegressor(n_estimators=RF_TREES, n_jobs=1, random_state=seed)
    raise ValueError(f"Unknown model '{model_name}'.")


@dataclass
class RegressionResult:
    """Fitted regression model with its evaluation arrays and metrics."""
    model: object
    model_name: str
    target: str
    features: list
    seed: int
    test_fraction: float
    split: str
    n_test: int
    n_train: int
    dropped: int = 0
    y_train: np.ndarray = None
    pred_train: np.ndarray = None
    y_test: np.ndarray = None
    pred_test: np.ndarray = None
    r2_train: float = float("nan")
    rmse_train: float = float("nan")
    r2_test: float = float("nan")
    rmse_test: float = float("nan")
    importances: dict = field(default_factory=dict)


def _importances(model, model_name, features):
    """Coefficients for linear models, impurity importances for the forest."""
    if model_name == "random_forest":
        return dict(zip(features, [float(v) for v in model.feature_importances_]))
    if model_name == "linear":
        return dict(zip(features, [float(v) for v in model.coef_]))
    # Polynomial models: report the coefficients of the expanded terms.
    names = model.named_steps["poly"].get_feature_names_out(features)
    coef = model.named_steps["ridge"].coef_
    return dict(zip(names, [float(v) for v in coef]))


def train_regressor(frame, target, features, model_name, seed, test_fraction,
                    split="random"):
    """Fit the chosen model on a seeded split and return the evaluation.

    split='random' (default) shuffles rows; split='by_catalyst' holds out
    whole catalysts so the test set contains unseen catalysts.
    """
    validate_selection(target, features, model_name)
    check_min_rows(len(frame))
    data = grouped_split(frame, features, target, test_fraction, seed, split)
    model = build_regressor(model_name, seed)
    model.fit(data["X_train"], data["y_train"])
    pred_train = model.predict(data["X_train"])
    pred_test = model.predict(data["X_test"])
    r2_tr, rmse_tr = r2_rmse(data["y_train"], pred_train)
    r2_te, rmse_te = r2_rmse(data["y_test"], pred_test)
    return RegressionResult(
        model=model, model_name=model_name, target=target, features=list(features),
        seed=seed, test_fraction=test_fraction, split=split, n_test=data["n_test"],
        n_train=data["n_train"],
        y_train=data["y_train"], pred_train=pred_train,
        y_test=data["y_test"], pred_test=pred_test,
        r2_train=r2_tr, rmse_train=rmse_tr, r2_test=r2_te, rmse_test=rmse_te,
        importances=_importances(model, model_name, features),
    )
