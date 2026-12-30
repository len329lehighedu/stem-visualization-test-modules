"""Validation of user input and split sizes, shared by all tabs."""
import numpy as np

MAX_POINTS = 300


def validate_points(points):
    """Return a float (n, 2) array with labels; raise ValueError with a readable message.

    points: iterable of (x1, x2, label) triples. Values must be finite numbers;
    labels must be -1 or +1.
    """
    try:
        arr = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Points must be numeric: enter two coordinates and a label.")
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("Each point needs exactly x1, x2 and a label.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Points must be finite: NaN or infinite values are not allowed.")
    if not np.all(np.isin(arr[:, 2], [-1.0, 1.0])):
        raise ValueError("Labels must be -1 or +1.")
    return arr


def check_capacity(count):
    """Raise ValueError when the total number of points is already at the cap."""
    if count >= MAX_POINTS:
        raise ValueError(f"Point limit reached: at most {MAX_POINTS} points are allowed.")


def validate_split(y_train, y_test):
    """Each class needs at least 2 training and 1 test point; raise ValueError otherwise."""
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    for cls in (-1, 1):
        if np.sum(y_train == cls) < 2:
            raise ValueError(f"Class {cls:+d} needs at least 2 training points.")
        if np.sum(y_test == cls) < 1:
            raise ValueError(f"Class {cls:+d} needs at least 1 test point.")
