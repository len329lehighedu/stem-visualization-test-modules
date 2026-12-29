"""Random forest fitting with training-only imputation."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from engine.check_datafile import TARGET

SPLITS = ("train", "validation", "test")


def fit_forest(df, split, inputs, n_estimators, max_depth, seed, n_jobs=-1):
    """Fit the forest on the training split and predict every split.

    The median imputer is fitted on training rows only. n_jobs only changes
    speed: sklearn draws the tree seeds from random_state up front, so the
    forest is the same for any n_jobs. Returns a dict with the model, imputer,
    predictions and targets per split, and impurity importances that sum to 1.
    """
    if not inputs:
        raise ValueError("Select at least one input column.")
    X_all = df[inputs].to_numpy(dtype=float)
    y_all = df[TARGET].to_numpy(dtype=float)
    tr, va, te = split["train"], split["validation"], split["test"]
    if len(tr) < 10:
        raise ValueError("Too few training rows for a forest.")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_tr = imputer.fit_transform(X_all[tr])
    model = RandomForestRegressor(
        n_estimators=int(n_estimators), max_depth=int(max_depth),
        min_samples_leaf=1, max_features=1.0, random_state=int(seed), n_jobs=int(n_jobs))
    model.fit(X_tr, y_all[tr])
    preds, targets = {}, {}
    for name, idx in (("train", tr), ("validation", va), ("test", te)):
        X = imputer.transform(X_all[idx])
        preds[name] = model.predict(X)
        targets[name] = y_all[idx]
    imp = np.asarray(model.feature_importances_, dtype=float)
    total = imp.sum()
    if total > 0:
        imp = imp / total
    return {"model": model, "imputer": imputer, "inputs": list(inputs),
            "predictions": preds, "targets": targets,
            "importances": imp, "seed": int(seed)}
