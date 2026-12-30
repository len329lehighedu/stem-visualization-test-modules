"""Stratified split, SVC and exact linear fitting, and the decision grid for the SVM module."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from engine.check_input import validate_split
from engine.linear_exact import solve_linear

TOL = 1e-8
GRID_SIZE = 60
RANGE = 4.0
ON_MARGIN = 1e-9   # support vectors: y f <= 1 (on or inside the margin), with a rounding allowance


class Engine:
    """Fits SVM models on a train/test split; never uses test rows for fitting."""

    def make_split(self, data, test_fraction=0.3, seed=0):
        """Stratified split of indices; returns dict with x, label, train, test."""
        idx = np.arange(len(data["label"]))
        train, test = train_test_split(
            idx, test_size=test_fraction, stratify=data["label"], random_state=seed
        )
        validate_split(data["label"][train], data["label"][test])
        return {
            "x": np.asarray(data["x"], dtype=float).copy(),
            "label": np.asarray(data["label"]).copy(),
            "train": np.sort(train),
            "test": np.sort(test),
        }

    def fit(self, split, kernel="linear", c=1.0, gamma=1.0):
        """Refit on training rows only; return model dict.

        Linear: the exact optimum (engine/linear_exact.py), so w, b and 2/||w|| are reliable
        at large C. RBF: scikit-learn SVC. Keys: kernel, c, gamma, w (linear only), b,
        support_indices (into all points: y f <= 1 for linear, SVC support for RBF),
        support_count, margin_width (linear only, 2/||w||), train_accuracy, test_accuracy,
        f_all and y_all (decision values and labels of every point, for the change report),
        clf (RBF only).
        """
        if kernel not in ("linear", "rbf"):
            raise ValueError("Kernel must be linear or rbf.")
        tr, te = split["train"], split["test"]
        x, y = split["x"], split["label"]
        validate_split(y[tr], y[te])
        if kernel == "linear":
            sol = solve_linear(x[tr], y[tr], float(c))
            w, b = sol["w"], sol["b"]
            f_all = x @ w + b
            # SVC's rule: class +1 when the decision value is positive.
            predict = np.where(f_all > 0, 1, -1)
            on_or_inside = tr[y[tr] * f_all[tr] <= 1 + ON_MARGIN]
            result = {
                "kernel": kernel, "c": float(c), "gamma": float(gamma), "clf": None,
                "w": w, "b": float(b), "margin_width": 2.0 / float(np.linalg.norm(w)),
                "support_indices": on_or_inside, "support_count": int(len(on_or_inside)),
                "train_accuracy": float(np.mean(predict[tr] == y[tr])),
                "test_accuracy": float(np.mean(predict[te] == y[te])),
                "f_all": f_all, "y_all": np.asarray(y).copy(),
            }
            return result
        clf = SVC(kernel="rbf", C=float(c), gamma=float(gamma), tol=TOL)
        clf.fit(x[tr], y[tr])
        return {
            "kernel": kernel, "c": float(c), "gamma": float(gamma), "clf": clf,
            "w": None, "b": float(clf.intercept_[0]), "margin_width": None,
            "support_indices": tr[clf.support_], "support_count": int(len(clf.support_)),
            "train_accuracy": float(clf.score(x[tr], y[tr])),
            "test_accuracy": float(clf.score(x[te], y[te])),
            "f_all": clf.decision_function(x), "y_all": np.asarray(y).copy(),
        }

    def decision_grid(self, model, grid_size=GRID_SIZE):
        """Return x1, x2 grid vectors and f on the grid over [-4, 4]^2."""
        g = np.linspace(-RANGE, RANGE, grid_size)
        xx, yy = np.meshgrid(g, g)
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        if model["kernel"] == "linear":
            f = pts @ model["w"] + model["b"]
        else:
            f = model["clf"].decision_function(pts)
        return {"x1": g, "x2": g, "f": f.reshape(xx.shape)}
