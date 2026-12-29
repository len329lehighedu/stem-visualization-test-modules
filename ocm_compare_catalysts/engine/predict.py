"""Predict C2 yield and class for new operating conditions."""
import numpy as np
import pandas as pd


def _build_row(features, operating_inputs, median_row):
    """Build a one-row frame; features not in the sliders take the dataset median."""
    values = {}
    for f in features:
        values[f] = operating_inputs[f] if f in operating_inputs else float(median_row[f])
    return pd.DataFrame([values], columns=features)


def predict_c2(regression_result, classifier_result, operating_inputs, frame=None):
    """Return (predicted C2y, class label) for the operating conditions.

    Raises ValueError when no regression model has been trained. The class label
    is 'high' or 'low' when a classifier is trained, otherwise 'no classifier'.
    """
    if regression_result is None:
        raise ValueError("No regression model is trained yet; train one in the Regression tab.")
    median_row = frame.median(numeric_only=True) if frame is not None else {}
    reg_row = _build_row(regression_result.features, operating_inputs, median_row)
    c2 = float(regression_result.model.predict(reg_row.values)[0])
    if classifier_result is None:
        return c2, "no classifier trained"
    clf_row = _build_row(classifier_result.features, operating_inputs, median_row)
    pred = int(classifier_result.model.predict(clf_row.values)[0])
    label = "high" if pred == 1 else "low"
    return c2, label
