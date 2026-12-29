"""Tree and forest fitting, hard majority vote, metrics and depth curves."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from engine import moons
from engine.validate import check_controls

FEATURES = ["x1", "x2"]
VARIANCE_GRID = 60
VARIANCE_DRAWS = 30
DEPTHS = list(range(1, 21))


def fit_tree(train_df, max_depth, seed):
    """Single CART tree with Gini impurity and no leaf-size floor.

    random_state fixes tie-breaking so the same seed gives identical predictions.
    """
    model = DecisionTreeClassifier(
        criterion="gini", max_depth=int(max_depth), min_samples_leaf=1, random_state=int(seed)
    )
    model.fit(train_df[FEATURES].to_numpy(), train_df["label"].to_numpy())
    return model


def fit_forest(train_df, max_depth, n_trees, seed):
    """Bootstrap forest: one feature per split, Gini impurity, same depth cap."""
    model = RandomForestClassifier(
        n_estimators=int(n_trees),
        criterion="gini",
        max_depth=int(max_depth),
        min_samples_leaf=1,
        max_features=1,
        bootstrap=True,
        random_state=int(seed),
    )
    model.fit(train_df[FEATURES].to_numpy(), train_df["label"].to_numpy())
    return model


def hard_vote(forest, points):
    """Majority vote over estimators_ on each point (ties go to class 1)."""
    votes = np.zeros(points.shape[0])
    for est in forest.estimators_:
        votes += est.predict(points)
    n = len(forest.estimators_)
    return (votes * 2 >= n).astype(int)


def predict_labels(model, points, is_forest):
    """Hard labels: majority vote for forests, direct prediction for trees."""
    if is_forest:
        return hard_vote(model, points)
    return model.predict(points)


def accuracy(model, df, is_forest):
    """Fraction of rows in df predicted correctly."""
    pred = predict_labels(model, df[FEATURES].to_numpy(), is_forest)
    return float(np.mean(pred == df["label"].to_numpy()))


def gap(model, train_df, test_df, is_forest):
    """Train accuracy minus test accuracy."""
    return accuracy(model, train_df, is_forest) - accuracy(model, test_df, is_forest)


def depth_curve(train_df, test_df, depths, seed):
    """Tree train and test accuracy for each depth."""
    rows = []
    for d in depths:
        tree = fit_tree(train_df, d, seed)
        rows.append({
            "max_depth": int(d),
            "train_acc": accuracy(tree, train_df, False),
            "test_acc": accuracy(tree, test_df, False),
        })
    return pd.DataFrame(rows, columns=["max_depth", "train_acc", "test_acc"])


def prediction_variance(train_frames, grid_points, model_kind, max_depth, n_trees):
    """Average per-point variance p(1-p) of hard labels across training draws.

    p is the fraction of draws predicting class 1 at that grid point. The
    variance is bounded by 0.25, reached when draws split evenly.
    """
    preds = []
    for i, frame in enumerate(train_frames):
        if model_kind == "tree":
            model = fit_tree(frame, max_depth, i)
            preds.append(model.predict(grid_points))
        elif model_kind == "forest":
            model = fit_forest(frame, max_depth, n_trees, i)
            preds.append(hard_vote(model, grid_points))
        else:
            raise ValueError("model_kind must be 'tree' or 'forest'")
    stack = np.vstack(preds).astype(float)
    p = stack.mean(axis=0)
    return p * (1.0 - p)


class Engine:
    """Thin facade used by the tabs; holds no state between calls."""

    make_train = staticmethod(moons.make_train)
    make_test = staticmethod(moons.make_test)
    grid = staticmethod(moons.grid)
    fit_tree = staticmethod(fit_tree)
    fit_forest = staticmethod(fit_forest)
    hard_vote = staticmethod(hard_vote)
    predict_labels = staticmethod(predict_labels)
    accuracy = staticmethod(accuracy)
    gap = staticmethod(gap)
    depth_curve = staticmethod(depth_curve)
    prediction_variance = staticmethod(prediction_variance)
    check_controls = staticmethod(check_controls)
    depths = DEPTHS
    variance_grid = VARIANCE_GRID
    variance_draws = VARIANCE_DRAWS
