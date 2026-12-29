"""Classifier training for high C2 yield."""
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import validate_selection
from .metrics import classification_metrics
from .splitting import grouped_split
from .data_io import check_min_rows

SVM_MAX_ROWS = 4000


def label_high_c2(y, threshold):
    """Return 1 where C2y >= threshold, else 0."""
    return (np.asarray(y) >= threshold).astype(int)


def build_classifier(name, kernel, C, seed):
    """Return an unfitted standardized classifier pipeline."""
    if name == "svm":
        est = SVC(kernel=kernel, C=C, random_state=seed)
    elif name == "logistic_regression":
        est = LogisticRegression(max_iter=1000, random_state=seed)
    else:
        raise ValueError(f"Unknown classifier '{name}'.")
    return Pipeline([("scale", StandardScaler()), ("clf", est)])


@dataclass
class ClassifierResult:
    """Fitted classifier with test-set metrics."""
    model: object
    classifier: str
    svm_kernel: str
    svm_c: float
    threshold: float
    features: list
    seed: int
    split: str
    n_test: int
    n_train_used: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: np.ndarray


def train_classifier(frame, features, threshold, classifier, svm_kernel, svm_c,
                     seed, test_fraction, split="random"):
    """Label, split, fit and evaluate on the test split.

    Raises ValueError if one class is missing in the train or test split.
    """
    validate_selection("C2y", features)
    check_min_rows(len(frame))
    labelled = frame.copy()
    labelled["label"] = label_high_c2(labelled["C2y"], threshold)
    data = grouped_split(labelled, features, "label", test_fraction, seed, split)
    y_tr, y_te = data["y_train"], data["y_test"]
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        raise ValueError(
            "One class is empty in the train or test split; change the threshold "
            "or test fraction.")
    X_tr, n_used = data["X_train"], len(y_tr)
    if classifier == "svm" and len(y_tr) > SVM_MAX_ROWS:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(y_tr), SVM_MAX_ROWS, replace=False)
        X_tr, y_tr, n_used = X_tr[idx], y_tr[idx], SVM_MAX_ROWS
        if len(np.unique(y_tr)) < 2:
            raise ValueError("One class is empty after SVM subsampling; change the threshold.")
    model = build_classifier(classifier, svm_kernel, svm_c, seed)
    model.fit(X_tr, y_tr)
    pred = model.predict(data["X_test"])
    m = classification_metrics(y_te, pred)
    return ClassifierResult(
        model=model, classifier=classifier, svm_kernel=svm_kernel, svm_c=svm_c,
        threshold=threshold, features=list(features), seed=seed, split=split,
        n_test=data["n_test"], n_train_used=n_used,
        accuracy=m["accuracy"], precision=m["precision"], recall=m["recall"],
        f1=m["f1"], confusion=m["confusion"],
    )
