"""Logistic model: pre-fit, scoring, decisions, confusion metrics and cost grid."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

COST_THRESHOLDS = np.round(np.arange(1, 100) / 100.0, 2)


def fit_default(z, defaulted):
    """Pre-fit an unpenalised logistic regression once; return b0..b3."""
    clf = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    clf.fit(z, defaulted.astype(int))
    return {
        "b0": float(clf.intercept_[0]),
        "b1": float(clf.coef_[0, 0]),
        "b2": float(clf.coef_[0, 1]),
        "b3": float(clf.coef_[0, 2]),
    }


def _vector(weights):
    """Coefficient vector b1..b3 from a weights dict."""
    return np.array([weights["b1"], weights["b2"], weights["b3"]], dtype=float)


def predict_proba(weights, z):
    """Return (score, probability) arrays for standardised inputs z (n x 3)."""
    s = float(weights["b0"]) + np.asarray(z, dtype=float) @ _vector(weights)
    return s, expit(s)


def score_one(z, weights):
    """Score, probability and per-term contributions for one applicant."""
    z = np.asarray(z, dtype=float).ravel()
    terms = _vector(weights) * z
    score = float(weights["b0"] + terms.sum())
    return {
        "score": score,
        "probability": float(expit(score)),
        "contributions": {
            "intercept": float(weights["b0"]),
            "income": float(terms[0]),
            "debt ratio": float(terms[1]),
            "years employed": float(terms[2]),
        },
    }


def decide(p, threshold):
    """True where the applicant is refused (p at or above threshold)."""
    return np.asarray(p) >= threshold


def _ratio(num, den):
    """Return num/den, or None when the denominator is zero."""
    return None if den == 0 else num / den


def confusion(refused, defaulted):
    """Confusion counts and metrics; positive class is default (refused)."""
    refused = np.asarray(refused, dtype=bool)
    defaulted = np.asarray(defaulted, dtype=bool)
    tp = int(np.sum(refused & defaulted))
    fp = int(np.sum(refused & ~defaulted))
    fn = int(np.sum(~refused & defaulted))
    tn = int(np.sum(~refused & ~defaulted))
    n = tp + fp + fn + tn
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "approved": fn + tn, "refused": tp + fp, "n": n,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "accuracy": (tp + tn) / n,
    }


def baseline(defaulted):
    """Approve-everyone baseline: no one refused."""
    defaulted = np.asarray(defaulted, dtype=bool)
    return confusion(np.zeros_like(defaulted), defaulted)


def cost_grid(p, defaulted, cost_ratio):
    """Cost = ratio*FN + FP over thresholds 0.01-0.99.

    Ties go to the smallest threshold (np.argmin returns the first minimum).
    """
    p = np.asarray(p, dtype=float)
    defaulted = np.asarray(defaulted, dtype=bool)
    costs = np.empty(len(COST_THRESHOLDS))
    for i, t in enumerate(COST_THRESHOLDS):
        refused = p >= t
        fn = np.sum(~refused & defaulted)
        fp = np.sum(refused & ~defaulted)
        costs[i] = cost_ratio * fn + fp
    best = float(COST_THRESHOLDS[int(np.argmin(costs))])
    return COST_THRESHOLDS.copy(), costs, best
